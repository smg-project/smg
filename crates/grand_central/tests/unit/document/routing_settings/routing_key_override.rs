//! Cases of the routing key's settings: where the configured headers of a
//! key land, and what the sticky override writes.

use super::*;

#[test]
fn the_headers_of_a_routing_key_land_where_the_policy_reads_its_key() {
    let keyed = |policy: &str, headers: &[&str]| {
        let mut keyed = config(at_flag_defaults(policy));
        keyed.routing_key_override.headers =
            headers.iter().map(|name| (*name).to_string()).collect();
        keyed
    };

    // The manual policy reads the configured headers, then the routing
    // key header. Its rule names them: the first is the sticky one, and
    // the rule lists them where there is more than one, each once and
    // lowercase.
    let both = |document: &mut Value| {
        document["view"]["headers"] = json!(["x-session-id", "x-smg-routing-key"]);
        let sessions = &mut document["sessions"]["manual"];
        sessions["sticky_header"] = json!("x-session-id");
        sessions["headers"] = json!(["x-session-id", "x-smg-routing-key"]);
    };
    let listed = ["X-Session-Id", "x-smg-routing-key", "x-session-id"];
    assert_eq!(
        keyed("manual", &listed).policy_document(),
        Ok(edited(preset("manual"), both))
    );
    assert_eq!(
        keyed("manual", &["x-session-id"]).policy_document(),
        Ok(edited(preset("manual"), both)),
        "the routing key header is read behind a configured one that is not it"
    );
    assert_eq!(
        keyed("manual", &[]).policy_document(),
        Ok(preset("manual")),
        "with no header configured the manual policy still reads the routing key header"
    );

    // The prefix ring reads the configured headers alone, and none is no
    // block. The hash ring reads the routing key header behind them.
    let sources = |name: &str, sources: Value| {
        edited(preset(name), |document| {
            document["bindings"][0]["routing_key"] = json!({ "sources": sources });
        })
    };
    assert_eq!(
        keyed("prefix_hash", &["x-session-id", "X-Other-Key"]).policy_document(),
        Ok(sources(
            "prefix_hash",
            json!([{ "header": "x-session-id" }, { "header": "x-other-key" }])
        ))
    );
    assert_eq!(
        keyed("prefix_hash", &[]).policy_document(),
        Ok(edited(preset("prefix_hash"), |document| {
            document["bindings"][0]["routing_key"] = Value::Null;
        }))
    );
    assert_eq!(
        keyed("consistent_hashing", &["x-session-id"]).policy_document(),
        Ok(sources(
            "consistent_hashing",
            json!([
                { "header": "x-session-id" },
                { "header": "x-smg-routing-key" },
                { "header": "x-forwarded-for", "client": true },
                { "header": "cookie", "client": true },
                { "header": "x-smg-target-worker", "target": true }
            ])
        ))
    );

    // Eight sources bound a block. The manual policy's rule holds the
    // configured headers, bounded by the view: 256 with the routing key
    // header.
    let eight: Vec<String> = (0..8).map(|n| format!("x-key-{n}")).collect();
    let eight: Vec<&str> = eight.iter().map(String::as_str).collect();
    assert_eq!(
        refusal(&keyed("consistent_hashing", &eight)).0,
        "routing_key_override.headers"
    );
    assert!(keyed("manual", &eight).policy_document().is_ok());
    // The hash ring's two client sources are counted apart: seven
    // configured headers and the routing key header are its eight.
    let seven = keyed("consistent_hashing", &eight[..7]);
    let written = seven.policy_document().expect("eight sources");
    assert!(validated(&written).is_ok());

    // The hash ring reads a configured `x-forwarded-for` both ways,
    // within the cap as a session's key and whole as a client's. The
    // document names it twice, and the controller's check takes it.
    let both_ways = keyed("consistent_hashing", &["x-forwarded-for"]);
    let document = sources(
        "consistent_hashing",
        json!([
            { "header": "x-forwarded-for" },
            { "header": "x-smg-routing-key" },
            { "header": "x-forwarded-for", "client": true },
            { "header": "cookie", "client": true },
            { "header": "x-smg-target-worker", "target": true }
        ]),
    );
    assert_eq!(both_ways.policy_document().as_ref(), Ok(&document));
    assert!(validated(&document).is_ok());

    // No other policy reads a key, so its document names no source.
    let keyed_policies = ["manual", "prefix_hash", "consistent_hashing"];
    for name in PRESETS
        .iter()
        .filter(|name| !keyed_policies.contains(*name))
    {
        assert_eq!(
            keyed(name, &["x-session-id"]).policy_document(),
            Ok(preset(name)),
            "{name}"
        );
    }
}

#[test]
fn the_override_adds_the_requests_id_where_a_policy_keeps_its_own_key() {
    let overridden = |policy: &str| {
        let mut overridden = config(at_flag_defaults(policy));
        overridden.routing_key_override.enabled = true;
        overridden
    };

    // The hash ring keeps its own placement under the override. Its
    // sources gain the request's id behind the headers, and every source
    // loses its turn and retry suffixes.
    assert_eq!(
        overridden("consistent_hashing").policy_document(),
        Ok(edited(preset("consistent_hashing"), |document| {
            document["bindings"][0]["routing_key"] = json!({
                "sources": [
                    { "header": "x-smg-routing-key" },
                    { "rid": true },
                    { "header": "x-forwarded-for", "client": true },
                    { "header": "cookie", "client": true },
                    { "header": "x-smg-target-worker", "target": true }
                ],
                "strip_lineage": true
            });
        }))
    );

    // The manual policy's rule says headers alone. The id and the strip
    // take the binding's block, and the rule then names no header.
    assert_eq!(
        overridden("manual").policy_document(),
        Ok(edited(preset("manual"), |document| {
            let binding = &mut document["bindings"][0];
            binding["routing_key"] = json!({
                "sources": [{ "header": "x-smg-routing-key" }, { "rid": true }],
                "strip_lineage": true
            });
            document["sessions"]["manual"]["sticky_header"] = json!("");
        }))
    );

    // Behind other configured headers the gateway reads the routing key
    // header as sent, and a block strips every source or none.
    let mut behind = overridden("consistent_hashing");
    behind.routing_key_override.headers = vec!["x-session-id".to_string()];
    assert_eq!(
        refusal(&behind),
        (
            "routing_key_override.headers",
            r#"["x-session-id"]"#.to_string()
        )
    );

    // The encode side reads no key and the override never places it.
    let mut plan = RoutingSettings {
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: Some(PolicySettings::RoundRobin),
            prefill_policy: Some(PolicySettings::ConsistentHashing),
            decode_policy: Some(PolicySettings::ConsistentHashing),
        },
        ..config(PolicySettings::RoundRobin)
    };
    plan.routing_key_override.enabled = true;
    let sources = plan.policy_document().map(|document| {
        document
            .bindings
            .first()
            .and_then(|binding| binding.routing_key.as_ref())
            .map(|key| key.sources.len())
    });
    assert_eq!(sources, Ok(Some(5)));
}

/// Beside a policy that reads no key the override lands as a session
/// rule on the policy's own binding: the gateway's sticky map in the
/// document's words. The key is the configured headers, then the
/// request's id, each without its turn and retry suffixes, and the view
/// lists the headers, so the rule's cap reads the key's text. The
/// controller's check takes the document, and its engine asks its host
/// for the count of a key's requests on a worker.
#[test]
fn the_override_lands_as_a_session_rule_beside_a_policy_that_reads_no_key() {
    for name in PLACED {
        let expected = edited(preset(name), |document| {
            document["view"]["headers"] = json!(["x-smg-routing-key"]);
            let binding = &mut document["bindings"][0];
            binding["routing_key"] = json!({
                "sources": [{ "header": "x-smg-routing-key" }, { "rid": true }],
                "strip_lineage": true
            });
            binding["sessions"] = json!("sticky");
            document["sessions"]["sticky"] = json!({
                "ttl_s": 14_400,
                "sweep_s": 60,
                "assignment": "delegate",
                "inflight_cap": 2,
                "recovery": "latest",
                "rule_placed": "untold"
            });
        });
        assert_eq!(sticky(name).policy_document().as_ref(), Ok(&expected));
        let applied = validated(&expected).expect("the controller takes the document");
        assert!(applied.engine().needs().session_in_flight, "{name}");
    }
}

/// Beside the prefix ring the override lands as the same session rule
/// over the same sources: the configured headers, then the request's
/// own id, each without its turn and retry suffixes. The ring reads a
/// key too. A header's key leads the prompt, as under the policy alone:
/// the gateway hands its policy that key without its suffixes
/// (`model_gateway/src/policies/registry.rs:646`). The key the
/// request's own id hands names the session alone: the gateway's policy
/// never hashes it (`model_gateway/src/policies/prefix_hash.rs:384`).
/// With no header configured the id is the one source.
#[test]
fn the_override_lands_as_a_session_rule_beside_the_prefix_ring() {
    let expected = edited(preset("prefix_hash"), |document| {
        document["view"]["headers"] = json!(["x-smg-routing-key"]);
        let binding = &mut document["bindings"][0];
        binding["routing_key"] = json!({
            "sources": [{ "header": "x-smg-routing-key" }, { "rid": true }],
            "strip_lineage": true
        });
        binding["sessions"] = json!("sticky");
        document["sessions"]["sticky"] = json!({
            "ttl_s": 14_400,
            "sweep_s": 60,
            "assignment": "delegate",
            "inflight_cap": 2,
            "recovery": "latest",
            "rule_placed": "untold"
        });
    });
    let settings = sticky("prefix_hash");
    assert_eq!(settings.policy_document().as_ref(), Ok(&expected));
    let applied = validated(&expected).expect("the controller takes the document");
    assert!(applied.engine().needs().session_in_flight);

    let mut bare = sticky("prefix_hash");
    bare.routing_key_override.headers.clear();
    let document = bare.policy_document().expect("a document");
    assert!(validated(&document).is_ok(), "{document:?}");
    let binding = document.bindings.into_iter().next().expect("the binding");
    let key = binding.routing_key.expect("the key's sources");
    assert_eq!(key.sources.len(), 1);
    assert!(key.sources[0].rid && key.strip_lineage);
    assert!(document.view.headers.is_empty());
}

/// The override's rule stands in the way of one pick. `passthrough`
/// picks alone, so the document's answer for its place is one pick
/// under the settings as they default. Under the override the answer
/// names the rule: no caller is told to pick by itself past a pinned
/// key.
#[test]
fn the_overrides_rule_keeps_a_place_from_one_pick() {
    let place_of = |settings: RoutingSettings| {
        let document = settings.policy_document().expect("a document");
        let applied = validated(&document).expect("the controller takes the document");
        let place = applied.engine().place_for("", Phase::Single);
        let ruled = Place::NotAlone {
            profile: "passthrough",
            in_the_way: InTheWay::Sessions,
        };
        (matches!(place, Place::Alone(_)), place == ruled)
    };
    let plain = config(at_flag_defaults("passthrough"));
    assert_eq!(place_of(plain), (true, false));
    assert_eq!(place_of(sticky("passthrough")), (false, true));
}

/// Checks `document` in a stock controller's catalog beside the same
/// document with the word `told` on each binding's rule, which states
/// `untold` as the settings write it. The two answers are one: the word
/// costs the document nothing there. Says whether the catalog takes the
/// document whole.
fn taken_on_file_as_told(document: &PolicySpec, row: &str) -> bool {
    let served = StageRegistry::builtin();
    let on_file = |document: &PolicySpec| document.validate_in(&served, &[]).err();
    let told = edited(document.clone(), |document| {
        let rules = document["sessions"]
            .as_object_mut()
            .expect("the document's rules");
        for rule in rules.values_mut() {
            let word = &mut rule["rule_placed"];
            assert_eq!(*word, json!("untold"), "{row}");
            *word = json!("told");
        }
    });
    let answer = on_file(document);
    assert_eq!(answer, on_file(&told), "{row}");
    answer.is_none()
}

/// A stock controller takes the override's rule on a pair. The document
/// the settings write for a pair mode under the override checks in its
/// catalog as the same document does with the rule's word `told`. The
/// rule keeps what it places from the profile, and a controller's file of
/// leases keeps each side's word of a pair. So it holds under every
/// policy the override places and the prefix ring, and the document under
/// `random` is taken whole.
#[test]
fn a_stock_controller_takes_the_overrides_rule_on_a_pair() {
    let said = |name: &str| {
        let pair = RoutingSettings {
            mode: pair_mode(None, None),
            ..sticky(name)
        };
        pair.policy_document().expect("the pair mode's document")
    };
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        taken_on_file_as_told(&said(name), name);
    }
    assert!(taken_on_file_as_told(&said("random"), "random"));
}

/// A stock controller takes the override's rule under a plan with an
/// encode side too. The encode mode says its three sides under one
/// binding with the rule a pair mode's binding holds, and a gateway of
/// many routers binds a single request behind it with the rule too
/// (`the_override_lands_on_the_pair_of_a_plan_with_an_encode_side`). An
/// encode request's pair is filed as a pair's is, each side under its own
/// word. So each document checks in a controller's catalog as it does
/// with the rule's word `told`, and the two under `random` are taken
/// whole.
#[test]
fn a_stock_controller_takes_the_overrides_rule_under_an_encode_side() {
    let said = |name: &str, many: bool| {
        let encode = RoutingSettings {
            mode: ModeSettings::EncodePrefillDecode {
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            ..sticky(name)
        };
        let encode = if many { many_routers(encode) } else { encode };
        let document = encode.policy_document();
        document.unwrap_or_else(|refusal| panic!("{name}, many routers {many}: {refusal}"))
    };
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        for many in [false, true] {
            let document = said(name, many);
            let row = format!("{name}, many routers {many}");
            assert_eq!(document.bindings[0].plan, Some(PlanName::Epd), "{row}");
            taken_on_file_as_told(&document, &row);
        }
    }
    assert!(taken_on_file_as_told(&said("random", false), "random"));
    assert!(taken_on_file_as_told(
        &said("random", true),
        "random, many routers"
    ));
}

/// The override's own settings land in its rule. A key's first worker
/// is drawn by the assignment, and the pins' order follows it: the
/// latest worker leads under `delegate`, the first under the sticky
/// map's own three. Either time at zero pins a key for ever. Each
/// configured header is a source, lowercase and once, ahead of the
/// request's id, and with none configured the id is the one source.
#[test]
fn the_overrides_settings_land_in_its_session_rule() {
    let written = |set: &dyn Fn(&mut RoutingKeyOverrideSettings)| {
        let mut sticky = sticky("random");
        set(&mut sticky.routing_key_override);
        let document = sticky.policy_document().expect("a document");
        assert!(validated(&document).is_ok(), "{document:?}");
        let rule = document.rule(0).cloned().expect("the override's rule");
        let binding = document.bindings.into_iter().next().expect("the binding");
        let key = binding.routing_key.expect("the key's sources");
        (rule, key, document.view.headers)
    };
    for (assignment, recovery) in [
        (Assignment::Delegate, Recovery::Latest),
        (Assignment::Random, Recovery::Original),
        (Assignment::MinLoad, Recovery::Original),
        (Assignment::MinGroup, Recovery::Original),
    ] {
        let (rule, ..) = written(&|sticky| sticky.assignment_mode = assignment);
        assert_eq!((rule.assignment, rule.recovery), (assignment, recovery));
        // The rule reads nothing of the policy beside it.
        let mut other = sticky("power_of_two");
        other.routing_key_override.assignment_mode = assignment;
        let document = other.policy_document().expect("a document");
        assert!(validated(&document).is_ok(), "{document:?}");
        let beside = document.rule(0);
        assert_eq!(beside, Some(&rule), "{assignment:?} beside power_of_two");
    }

    let times = |idle, interval| {
        let (rule, ..) = written(&|sticky| {
            sticky.max_idle_secs = idle;
            sticky.eviction_interval_secs = interval;
        });
        (rule.ttl_s, rule.sweep_s)
    };
    assert_eq!(times(600, 30), (600, 30));
    assert_eq!(times(0, 30), (u32::MAX, u32::MAX));
    assert_eq!(times(600, 0), (u32::MAX, u32::MAX));
    assert_eq!(times(0, 0), (u32::MAX, u32::MAX));
    let mut past = sticky("random");
    past.routing_key_override.max_idle_secs = u64::from(u32::MAX);
    assert_eq!(
        refusal(&past),
        ("routing_key_override.max_idle_secs", u32::MAX.to_string())
    );
    past.routing_key_override.max_idle_secs = 600;
    past.routing_key_override.eviction_interval_secs = u64::from(u32::MAX);
    assert_eq!(
        refusal(&past).0,
        "routing_key_override.eviction_interval_secs"
    );

    let sources = |headers: &[&str]| {
        let (_, key, view) = written(&|sticky| {
            sticky.headers = headers.iter().map(|name| (*name).to_string()).collect();
        });
        assert!(key.strip_lineage);
        let read: Vec<&str> = key
            .sources
            .iter()
            .map(|source| source.header.as_deref().unwrap_or("rid"))
            .collect();
        (read.join(" "), view.join(" "))
    };
    assert_eq!(
        sources(&["X-Session-Id", "x-smg-routing-key", "x-session-id"]),
        (
            "x-session-id x-smg-routing-key rid".to_string(),
            "x-session-id x-smg-routing-key".to_string()
        )
    );
    assert_eq!(sources(&[]), ("rid".to_string(), String::new()));
}

/// The override's rule lands under a plan with an encode side as it
/// lands on a pair: it places the pair's two sides, each by its own
/// session, and no item. The gateway's sticky map pins a key a role at a
/// time, single, prefill or decode, and has no role for an encoder
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`). An item
/// goes to its encoder by the encode policy, with no key of the request's
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs`,
/// `assign_encode_workers`).
///
/// So the encode mode says its three sides under one binding, with the
/// rule and the key's sources a pair mode's binding holds. It does under
/// every policy the rule lands beside, the prefix ring among them. A
/// gateway of many routers binds a single request behind that binding,
/// with the rule too. A gateway's check takes each document.
#[test]
fn the_override_lands_on_the_pair_of_a_plan_with_an_encode_side() {
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        let pair = RoutingSettings {
            mode: pair_mode(None, None),
            ..sticky(name)
        };
        let pair = pair.policy_document().expect("the pair mode's document");
        let (rule, key) = (pair.rule(0), &pair.bindings[0].routing_key);
        assert!(rule.is_some_and(|rule| rule.sides.is_none()));
        let encode = RoutingSettings {
            mode: ModeSettings::EncodePrefillDecode {
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
            ..sticky(name)
        };
        for (encode, bindings) in [(encode.clone(), 1), (many_routers(encode), 2)] {
            let row = format!("{name}, many routers: {}", encode.enable_igw);
            let document = encode.policy_document();
            let document = document.unwrap_or_else(|refusal| panic!("{row}: {refusal}"));
            assert_eq!(document.bindings.len(), bindings, "{row}");
            let sides = &document.bindings[0];
            assert_eq!(sides.plan, Some(PlanName::Epd), "{row}");
            assert_eq!((document.rule(0), &sides.routing_key), (rule, key), "{row}");
            let ruled = (0..bindings).all(|at| document.rule(at) == rule);
            assert!(ruled, "{row}: the rule stands on each binding");
            assert_eq!(validated(&document).err(), None, "{row}");
        }
    }
}

/// A gateway of many routers under the override says its plan of three
/// sides, as it does without the override: the document of two families
/// a pair mode of one router says over HTTP, with the encode side ahead
/// of the pair's two. The binding of three sides and the binding of
/// every other request behind it each hold the override's rule over the
/// same sources. Its routers share one sticky map
/// (`model_gateway/src/routers/factory.rs`, `create_igw_routers`),
/// which pins a key a role at a time, single, prefill or decode
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`). So a
/// regular configuration says it as a pair configuration with no side
/// policy does, under every policy the override places.
///
/// The rule places the pair's two sides of that plan and no item, so an
/// encode request meets a binding with an encode side. A gateway's check
/// takes the document, and its engine asks its host for the count of a
/// key's requests on a worker.
#[test]
fn the_override_lands_as_a_session_rule_on_both_bindings_of_many_routers() {
    let rule = json!({
        "ttl_s": 14_400,
        "sweep_s": 60,
        "assignment": "delegate",
        "inflight_cap": 2,
        "recovery": "latest",
        "rule_placed": "untold"
    });
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        let pair = RoutingSettings {
            mode: pair_mode(None, None),
            ..sticky(name)
        };
        let one_router = pair
            .policy_document()
            .expect("the pair mode's document over HTTP");
        assert_eq!(
            one_router.bindings[0].plan,
            Some(PlanName::PdPair),
            "{name}"
        );
        let three = with_encode_side(one_router);
        for (kind, settings) in [("regular", sticky(name)), ("pair", pair)] {
            let said = many_routers(settings).policy_document();
            assert_eq!(said.as_ref(), Ok(&three), "{name}, {kind}");
        }
        let stated = Some(serde_json::from_value(rule.clone()).expect("a sessions rule"));
        assert_eq!(three.bindings.len(), 2, "{name}");
        assert_eq!(three.bindings[0].plan, Some(PlanName::Epd), "{name}");
        for at in 0..three.bindings.len() {
            assert_eq!(three.rule(at), stated.as_ref(), "{name}");
        }
        let applied = validated(&three).expect("a gateway's check takes the document");
        assert!(applied.engine().needs().session_in_flight, "{name}");
    }
    // With no header configured a key is the request's own id alone, of
    // many routers as of one.
    let mut by_id = RoutingSettings {
        mode: pair_mode(None, None),
        ..sticky("round_robin")
    };
    by_id.routing_key_override.headers = Vec::new();
    let one_router = by_id.policy_document().expect("the pair mode's document");
    for binding in &one_router.bindings {
        let key = serde_json::to_value(&binding.routing_key).expect("a written form");
        assert_eq!(key["sources"], json!([{ "rid": true }]));
    }
    let three = with_encode_side(one_router);
    assert_eq!(many_routers(by_id).policy_document(), Ok(three));
}

/// A pair may hold a side under `consistent_hashing`, which keeps a
/// routing key's handling to itself. The override then lands as the
/// session rule of the other side alone (the rule's `sides`), and the hash
/// side stays its own policy's.
/// The rule is the one the binding of single requests holds, with the
/// side named. A gateway's check takes the document, and its engine's
/// rule covers the one side.
///
/// The gateway's sticky map places a role at a time. Beside a side
/// under the hash policy it places the other side alone
/// (`model_gateway/src/policies/registry.rs`, `sticky_for`).
#[test]
fn the_overrides_rule_names_the_side_it_places_beside_a_side_that_reads_the_key() {
    use crate::engine::SessionSides;

    let ring = || Some(PolicySettings::ConsistentHashing);
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        let mixed = [
            (pair_mode(ring(), None), "decode", SessionSides::Decode),
            (pair_mode(None, ring()), "prefill", SessionSides::Prefill),
        ];
        for (mode, placed, covered) in mixed {
            let pair = RoutingSettings {
                mode,
                ..sticky(name)
            };
            let document = pair.policy_document().expect("the pair's document");
            let form = serde_json::to_value(&document).expect("a document serializes");
            // The pair's binding, then the binding of single requests.
            let bindings = form["bindings"].as_array().expect("the bindings");
            let [paired, single] = bindings.as_slice() else {
                panic!("{name}: a pair's binding and a single's, got {bindings:?}");
            };
            assert_eq!(paired["plan"], "pd-pair", "{name}");
            let single = &form["sessions"][single["sessions"].as_str().expect("the single's rule")];
            let paired = &form["sessions"][paired["sessions"].as_str().expect("the pair's rule")];
            assert_eq!(single.get("sides"), None, "{name}");
            let mut named = single.clone();
            named["sides"] = json!([placed]);
            assert_eq!(paired, &named, "{name}: the {placed} side");
            let applied = validated(&document).expect("a gateway's check takes the document");
            let engine = applied.engine();
            let rule = engine.binding("", Phase::Prefill);
            let rule = rule.and_then(|binding| binding.sessions);
            assert_eq!(rule.map(|rule| rule.sides), Some(covered), "{name}");
            assert!(engine.needs().session_in_flight, "{name}");
        }
    }
}

/// A mixed pair's document stands where no binding of the override is
/// written behind the pair's. Two configurations have none: the hash
/// policy as the main policy, and a gateway of one router over gRPC or
/// ZMQ, which plans the pair alone. The view lists the session's headers
/// alone, as under the override on a single binding. The hash side's
/// client sources stay in the binding's own list, where its ring reads
/// them, and a gateway's check takes the document.
#[test]
fn a_mixed_pairs_view_lists_no_client_header_where_no_single_rule_stands_behind_it() {
    let placed = || Some(at_flag_defaults("round_robin"));
    // The hash policy is the main one, and the prefill side's with it:
    // the binding of single requests holds no rule.
    let under_the_ring = RoutingSettings {
        mode: pair_mode(None, placed()),
        ..sticky("consistent_hashing")
    };
    // One router over gRPC or ZMQ binds no single request.
    let alone = |connection_mode| RoutingSettings {
        connection_mode,
        mode: pair_mode(Some(PolicySettings::ConsistentHashing), None),
        ..sticky("round_robin")
    };
    let single = sticky("round_robin").policy_document();
    let headers = single.expect("the single binding's document").view.headers;
    assert!(!headers.is_empty());
    for (settings, bindings) in [
        (under_the_ring, 2),
        (alone(ConnectionModeSetting::Grpc), 1),
        (alone(ConnectionModeSetting::Zmq), 1),
    ] {
        let document = settings.policy_document().expect("the pair's document");
        assert_eq!(document.bindings.len(), bindings);
        let paired = &document.bindings[0];
        let rule = document.rule(0).expect("the pair's rule");
        assert_eq!(rule.sides, Some(vec!["decode".to_owned()]));
        let rules = document.bindings.iter().filter(|b| b.sessions.is_some());
        assert_eq!(rules.count(), 1, "the pair's rule alone");
        assert_eq!(document.view.headers, headers);
        let key = paired.routing_key.as_ref().expect("the pair's key");
        assert!(key.sources.iter().any(|source| source.client));
        validated(&document).expect("a gateway's check takes the document");
    }
}

/// The settings name a side in a rule for that pair alone. Every other
/// document they write names none: no rule of it holds a `sides` key. The
/// case covers each preset's policy at its flags' defaults, alone and on
/// both sides of a pair, with the override on and with it off. The
/// settings write each of them: one they refused would fail the case.
#[test]
fn the_settings_name_no_side_in_any_other_document() {
    for name in PRESETS {
        for (paired, overridden) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut settings = config(at_flag_defaults(name));
            settings.routing_key_override.enabled = overridden;
            if paired {
                settings.mode = pair_mode(None, None);
            }
            let case = format!("{name}, a pair {paired}, the override {overridden}");
            let document = settings.policy_document().expect(&case);
            let mut rules = document.sessions.values();
            assert!(rules.all(|rule| rule.sides.is_none()), "{case}");
            let text = serde_json::to_string(&document).expect("a document serializes");
            assert!(!text.contains("\"sides\""), "{case}: {text}");
        }
    }
}

/// Beside sides that read the routing key themselves the override's rule
/// is the single binding's alone, and the plan of three sides stands: the
/// rule places no side of it. Beside a main policy that reads the key
/// itself the rule is the binding's of three sides alone, on the pair's
/// two sides. A model's binding there takes the
/// rule too, where its label names a policy the override places. Where
/// the override places no policy of the settings, such a model's binding
/// takes the rule alone. A label the settings cannot say is refused by
/// its own name, as in every gateway.
#[test]
fn many_routers_write_the_overrides_rule_where_the_override_places_a_request() {
    let rules = |document: &PolicySpec| -> Vec<bool> {
        let bindings = document.bindings.iter();
        bindings.map(|binding| binding.sessions.is_some()).collect()
    };
    let leads = |document: &PolicySpec| document.bindings.first().and_then(|first| first.plan);
    let ring = || Some(PolicySettings::ConsistentHashing);

    let mut rings = many_routers(RoutingSettings {
        mode: pair_mode(ring(), ring()),
        ..config(PolicySettings::RoundRobin)
    });
    rings.routing_key_override.enabled = true;
    rings.routing_key_override.headers = vec![MANUAL_SESSION_HEADER.to_string()];
    let three = rings
        .policy_document()
        .expect("the document of three sides");
    assert_eq!(leads(&three), Some(PlanName::Epd));
    assert_eq!(rules(&three), [false, true]);
    assert_eq!(validated(&three).err(), None);

    let mut ringed = many_routers(RoutingSettings {
        mode: pair_mode(
            Some(PolicySettings::RoundRobin),
            Some(PolicySettings::RoundRobin),
        ),
        ..config(PolicySettings::ConsistentHashing)
    });
    ringed.routing_key_override.enabled = true;
    ringed.routing_key_override.headers = vec![MANUAL_SESSION_HEADER.to_string()];
    let both = ringed
        .policy_document()
        .expect("the document of three sides");
    assert_eq!(leads(&both), Some(PlanName::Epd));
    assert_eq!(rules(&both), [true, false]);
    assert_eq!(validated(&both).err(), None);

    // A label names one more policy the override may place. Its model's
    // binding takes the rule, ahead of the main policy's own, which holds
    // none here.
    let labelled = with_labels(&ringed, &[("m", "round_robin")]).expect("a labelled document");
    assert_eq!(rules(&labelled), [true, true, false]);
    assert_eq!(labelled.bindings[1].matcher.model, "m");
    assert_eq!(validated(&labelled).err(), None);

    // Where every policy of the settings reads the key itself, the
    // override places a label's policy alone: the model's binding takes
    // the rule, and the main policy's own holds none.
    let mut keyed = many_routers(config(PolicySettings::ConsistentHashing));
    keyed.routing_key_override.enabled = true;
    keyed.routing_key_override.headers = vec![MANUAL_SESSION_HEADER.to_string()];
    let plain = keyed.policy_document().expect("the main policy's document");
    assert!(rules(&plain).iter().all(|rule| !rule), "{plain:?}");
    let alone = with_labels(&keyed, &[("m", "round_robin")]).expect("a labelled document");
    let own = alone.bindings.iter().position(|b| b.matcher.model == "m");
    let ruled: Vec<usize> = (0..alone.bindings.len())
        .filter(|&at| alone.bindings[at].sessions.is_some())
        .collect();
    assert_eq!(ruled, Vec::from_iter(own), "{alone:?}");
    assert!(own.is_some(), "the label's model is bound");
    assert_eq!(validated(&alone).err(), None);

    // A label the settings cannot say is refused by its own name, and its
    // host leaves it out: the model stays under the main policy's binding.
    // So the hash policy where the override's headers leave the routing
    // key header out, and a prefix ring beside another block size.
    let mut sized = many_routers(RoutingSettings {
        mode: pair_mode(
            Some(PolicySettings::RoundRobin),
            Some(PolicySettings::RoundRobin),
        ),
        ..config(cache_aware_over(48))
    });
    sized.routing_key_override.enabled = true;
    sized.routing_key_override.headers = vec!["x-routing-key".to_string()];
    let unlabelled = sized.policy_document().expect("a document");
    assert_eq!(rules(&unlabelled), [true, true]);
    for (label, refusal) in [
        ("consistent_hashing", "routing_key_override.headers = "),
        ("prefix_hash", "block_size = 16 and 48: "),
    ] {
        let refused = with_labels(&sized, &[("m", label)]);
        assert!(
            matches!(
                &refused,
                Err(RoutingSettingsError::Label { model, policy, reason })
                    if model == "m" && policy == label && reason.starts_with(refusal)
            ),
            "{label}: {refused:?}"
        );
    }
}

/// Where no prefix ring stands beside another block size and a gateway's
/// check takes the document of three sides, a gateway of many routers
/// says a mixed pair's document as a gateway of one router says it over
/// HTTP, with the encode side ahead of the pair's two. The override
/// places one side of the pair, and the rule of the binding of three
/// sides names that side. So
/// under every policy the rule lands beside, where the binding of single
/// requests holds the rule too, and under the hash policy as the main
/// one, where that binding's rule is the document's one. A gateway's
/// check takes each document.
#[test]
fn many_routers_name_the_side_the_override_places_beside_a_side_that_reads_the_key() {
    let ring = || Some(PolicySettings::ConsistentHashing);
    let mut pairs = Vec::new();
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        for (mode, placed) in [
            (pair_mode(ring(), None), "decode"),
            (pair_mode(None, ring()), "prefill"),
        ] {
            let pair = RoutingSettings {
                mode,
                ..sticky(name)
            };
            pairs.push((pair, placed, 2));
        }
    }
    // The hash policy is the main one, and the prefill side's with it.
    let under_the_ring = RoutingSettings {
        mode: pair_mode(None, Some(at_flag_defaults("round_robin"))),
        ..sticky("consistent_hashing")
    };
    pairs.push((under_the_ring, "decode", 1));
    for (pair, placed, ruled) in pairs {
        let one_router = pair
            .policy_document()
            .expect("the pair's document over HTTP");
        let rule = one_router.rule(0);
        let sides = rule.and_then(|rule| rule.sides.clone());
        assert_eq!(sides, Some(vec![placed.to_owned()]));
        let rules = one_router.bindings.iter().filter(|b| b.sessions.is_some());
        assert_eq!(rules.count(), ruled, "the {placed} side");
        validated(&one_router).expect("a gateway's check takes the document");
        let three = with_encode_side(one_router);
        let many = many_routers(pair).policy_document();
        assert_eq!(many.as_ref(), Ok(&three), "the {placed} side");
        validated(&three).expect("a gateway's check takes the document of three sides");
    }
}

/// The sticky override's rule reads no block. So the plan of three sides
/// keeps under it the one size it has without it, and no ring of many
/// routers is held to its own blocks for the rule. A policy that names a
/// size beside a prefix ring leaves both bindings at that size where the
/// controller's check takes the document: blocks of 48 tokens beside a
/// ring of 256, and blocks of 8 beside a ring of 8, the size the pair's
/// own document names for that ring. The ring is the decode side's, beside a
/// prefill side the override places or one that reads the key itself, or
/// it is the main policy's. A gateway of one router holds each ring to
/// the depth its key ends at: it plans the pair alone beside blocks of
/// 48. Beside blocks of 8, which the ring of 8 ends on, it says both
/// families at that size: the document of many routers but for the
/// encode side. Where the check refuses the document, the pair's own
/// plan stands with the rule, as a gateway of one router plans it: at
/// blocks of 512 tokens a ring of 256 holds no whole one.
#[test]
fn many_routers_keep_the_documents_one_block_size_under_the_override() {
    let ring = |depth: usize| {
        let mut ring = at_flag_defaults("prefix_hash");
        if let PolicySettings::PrefixHash {
            prefix_token_count, ..
        } = &mut ring
        {
            *prefix_token_count = depth;
        }
        ring
    };
    let over = |main: PolicySettings, prefill: PolicySettings, decode: PolicySettings| {
        let mut sized = RoutingSettings {
            mode: pair_mode(Some(prefill), Some(decode)),
            ..config(main)
        };
        sized.routing_key_override.enabled = true;
        sized
    };
    let sized = |blocks: usize, depth: usize| {
        let turns = PolicySettings::RoundRobin;
        over(cache_aware_over(blocks), turns, ring(depth))
    };
    let hash = PolicySettings::ConsistentHashing;
    let mixed = over(cache_aware_over(48), hash, ring(256));
    let under_the_ring = over(ring(256), cache_aware_over(48), cache_aware_over(48));
    let ruled = |binding: &BindingSpec| binding.sessions.is_some();
    for (settings, blocks, side) in [
        (sized(48, 256), 48, None),
        (sized(8, 8), 8, None),
        // A prefill side that reads the key itself: the pair's rule names
        // the ring's side.
        (mixed, 48, Some("decode")),
        // The ring is the main policy's, beside sides that name the size.
        (under_the_ring, 48, None),
    ] {
        let said = many_routers(settings.clone()).policy_document();
        let both = said.expect("the document of three sides");
        assert_eq!(both.bindings[0].plan, Some(PlanName::Epd), "{blocks}");
        let size = u32::try_from(blocks).ok();
        assert_eq!((both.bindings.len(), both.view.block_size), (2, size));
        assert!(both.bindings.iter().all(ruled), "{blocks}");
        let rule = both.rule(0);
        let sides = rule.and_then(|rule| rule.sides.clone());
        assert_eq!(sides, side.map(|side| vec![side.to_owned()]), "{blocks}");
        assert_eq!(validated(&both).err(), None, "{blocks}");
        // A gateway of one router plans the pair alone where the size
        // would end the ring's key short of its depth. Where the depth
        // ends on a block of the size it says both families at that
        // size: this document but for its encode side.
        let alone = pair_alone(&settings).expect("the pair's own document");
        let one_router = settings.policy_document();
        let one_router = one_router.expect("the document of one router");
        if blocks == 8 {
            assert_eq!(with_encode_side(one_router), both, "{blocks}");
        } else {
            assert_eq!(one_router, alone, "{blocks}");
        }
        // With the override off the gateway's document has the same size.
        let mut off = many_routers(settings);
        off.routing_key_override.enabled = false;
        let silent = off.policy_document().expect("the document with no rule");
        assert_eq!(silent.view.block_size, size, "{blocks}");
    }
    // The pair's own document names the size its ring of 8 tokens counts
    // in, the ring's depth, and the check takes it: held to its own
    // blocks, that ring keeps the gateway its start.
    let own = pair_alone(&many_routers(sized(8, 8))).expect("the pair's own document");
    assert_eq!(
        (own.view.block_size, validated(&own).err()),
        (Some(8), None)
    );

    let lost = sized(512, 256);
    let alone = pair_alone(&lost);
    let own = alone.as_ref().expect("the pair's own document");
    assert!(own.bindings[0].sessions.is_some());
    assert_eq!(validated(own).err(), None);
    assert_eq!(lost.policy_document(), alone);
    assert_eq!(many_routers(lost).policy_document(), alone);
}

/// The sticky override lands (`override_lands`) where it places one of
/// the settings' own policies in a gateway of many routers: the main
/// policy, the prefill side's or the decode side's, whichever it is, in
/// the regular mode, a pair mode and the encode mode. A side of the pair
/// the mode names no policy for runs the main one, and the encode mode's
/// pair answers as the pair mode's, whatever policy its encode side
/// names: the rule places no item. It lands under no other settings: the
/// override off, a gateway of one router, and three policies that read
/// the key themselves. The plan of two families is checked where it
/// lands.
#[test]
fn the_override_lands_where_it_places_a_policy_of_many_routers() {
    let ring = || PolicySettings::ConsistentHashing;
    let manual = || at_flag_defaults("manual");
    let turns = || PolicySettings::RoundRobin;
    for (main, prefill, decode, lands) in [
        (ring(), ring(), ring(), false),
        (manual(), manual(), manual(), false),
        (turns(), ring(), ring(), true),
        (ring(), turns(), manual(), true),
        (manual(), ring(), turns(), true),
        (turns(), turns(), turns(), true),
    ] {
        let sides = format!("{} and {}", prefill.name(), decode.name());
        let named = format!("{} over {sides}", main.name());
        let pair = pair_mode(Some(prefill.clone()), Some(decode.clone()));
        let encode = |encode_policy| ModeSettings::EncodePrefillDecode {
            encode_policy,
            prefill_policy: Some(prefill.clone()),
            decode_policy: Some(decode.clone()),
        };
        // The encode side under a policy the override would place: not read.
        for mode in [pair, encode(None), encode(Some(turns()))] {
            let asked = format!("{named}, {mode:?}");
            assert_eq!(override_lands(&mode, &main, true, true), lands, "{asked}");
            assert!(!override_lands(&mode, &main, false, true), "{asked}");
            assert!(!override_lands(&mode, &main, true, false), "{asked}");
        }
    }
    for name in PRESETS {
        let main = at_flag_defaults(name);
        let placed = PLACED.contains(&name) || name == "prefix_hash";
        for mode in [
            ModeSettings::Regular,
            pair_mode(None, None),
            pair_mode(Some(ring()), None),
            pair_mode(None, Some(ring())),
            ModeSettings::EncodePrefillDecode {
                encode_policy: None,
                prefill_policy: Some(ring()),
                decode_policy: None,
            },
        ] {
            let lands = override_lands(&mode, &main, true, true);
            assert_eq!(lands, placed, "{name}, {mode:?}");
        }
    }
}

/// Beside a pair whose two sides read no key the override lands as the
/// same session rule on the pair's binding, over the same sources, and
/// on the binding of single requests behind it. Nothing else of the
/// pair mode's document moves. The gateway's sticky map places each
/// role of a pair under the role's own key
/// (`model_gateway/src/policies/registry.rs`, `select_sticky`), and the
/// binding's rule places each side by its own session. A gateway's
/// check takes the document, where each side of a pick states its own
/// word of who placed it, and its engine asks its host for the count of
/// a key's requests on a worker.
#[test]
fn the_override_lands_as_a_session_rule_on_a_pair_whose_sides_read_no_key() {
    let paired = |settings: RoutingSettings| RoutingSettings {
        mode: pair_mode(None, None),
        ..settings
    };
    for name in PLACED.into_iter().chain(["prefix_hash"]) {
        let plain = paired(config(at_flag_defaults(name))).policy_document();
        let expected = edited(plain.expect("the pair mode's document"), |document| {
            document["view"]["headers"] = json!(["x-smg-routing-key"]);
            for binding in document["bindings"].as_array_mut().expect("the bindings") {
                binding["routing_key"] = json!({
                    "sources": [{ "header": "x-smg-routing-key" }, { "rid": true }],
                    "strip_lineage": true
                });
                binding["sessions"] = json!("sticky");
            }
            document["sessions"]["sticky"] = json!({
                "ttl_s": 14_400,
                "sweep_s": 60,
                "assignment": "delegate",
                "inflight_cap": 2,
                "recovery": "latest",
                "rule_placed": "untold"
            });
        });
        assert_eq!(expected.bindings.len(), 2, "{name}");
        assert_eq!(
            paired(sticky(name)).policy_document().as_ref(),
            Ok(&expected),
            "{name}"
        );
        let applied = validated(&expected).expect("a gateway's check takes the document");
        assert!(applied.engine().needs().session_in_flight, "{name}");
    }
}
