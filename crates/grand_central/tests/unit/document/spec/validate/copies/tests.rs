use serde_json::{json, Value};

use crate::{
    document::{
        spec::{PolicySpec, SpecError},
        AppliedSpec,
    },
    stages::registry::StageRegistry,
};

fn sending() -> StageRegistry {
    StageRegistry::builtin()
        .holding_labels()
        .naming_profiles()
        .stating_tenants()
        .sending_copies()
}

/// Two bindings of one live set, and a `shadow` on the second.
fn document(change: impl FnOnce(&mut Value)) -> PolicySpec {
    let mut document = json!({
        "apiVersion": "smg.policy/v1",
        "generation": 7,
        "view": { "labels": ["lane=live", "lane=trial", "lane", "zone=b"], "headers": ["x-team"] },
        "profiles": { "live": { "pick": "random" }, "next": { "pick": "round-robin" } },
        "tenants": { "team": {} },
        "bindings": [
            { "match": { "model": "small-*" }, "labels": ["lane=live"], "profile": "next" },
            { "labels": ["lane=live"], "profile": "live", "shadow": { "labels": ["lane=trial"] } }
        ]
    });
    change(&mut document);
    serde_json::from_value(document).expect("a policy document")
}

fn refused(change: impl FnOnce(&mut Value)) -> String {
    let refused = AppliedSpec::validate_in(&document(change), &sending(), &[]);
    refused.expect_err("the document is refused").to_string()
}

#[test]
fn a_shadow_is_taken_where_its_host_sends_the_copies() {
    let document = document(|_| {});
    let shadow = document.bindings[1].shadow.as_ref().expect("the shadow");
    assert_eq!(shadow.percent, None, "each request is copied");
    AppliedSpec::validate_in(&document, &sending(), &[]).expect("the document validates");

    let silent = StageRegistry::builtin().holding_labels();
    let refused = AppliedSpec::validate_in(&document, &silent, &[]);
    let lacks = SpecError::NotInBuild {
        path: "bindings[1].shadow".to_owned(),
        what: "sending a request's copy to other workers",
    };
    assert_eq!(refused.err(), Some(lacks));

    // What is wrong with the document is told ahead of what the host lacks.
    let malformed = |change: fn(&mut Value)| {
        let document = self::document(change);
        let refused = AppliedSpec::validate_in(&document, &silent, &[]);
        refused.expect_err("the document is refused").field_path()
    };
    let share = |document: &mut Value| document["bindings"][1]["shadow"]["percent"] = json!(0);
    assert_eq!(malformed(share), "bindings[1].shadow.percent");
    let beside = |document: &mut Value| {
        document["bindings"][1]["override"] = json!("allowed");
        document["bindings"][0]["profile"] = json!("nobody");
    };
    assert_eq!(malformed(beside), "bindings[0]");
}

#[test]
fn a_controller_asking_host_refuses_a_shadow_with_no_labels() {
    let asking = sending().asking_controller();
    let labelled = document(|_| {});
    let live_spec = AppliedSpec::validate_in(&labelled, &asking, &[])
        .expect("a controller-asking host takes a `shadow` with `labels`");
    assert!(live_spec.has_copies());
    let copies_doc = labelled.for_copies().expect("copies spec");
    let copies_spec =
        AppliedSpec::validate_in(&copies_doc, &sending(), &[]).expect("copies spec validates");
    assert!(
        !copies_spec.has_copies(),
        "for_copies spec carries no shadow of its own"
    );

    let unlabelled = document(|document| {
        document["bindings"][1]["shadow"] = json!({ "percent": 10 });
    });
    let refused = AppliedSpec::validate_in(&unlabelled, &asking, &[]);
    assert_eq!(
        refused.err(),
        Some(SpecError::NotInBuild {
            path: "bindings[1].shadow".to_owned(),
            what: "a `shadow` with no `labels`",
        })
    );
}

#[test]
fn no_worker_can_be_on_both_sides_of_a_shadow() {
    let live = |at: usize, labels: Value| {
        refused(move |document| document["bindings"][at]["labels"] = labels)
    };
    let apart = |at: usize, labels: &str| {
        format!(
            "bindings[{at}].labels = {labels} beside bindings[1].shadow.labels = [\"lane=trial\"] \
             is not a set of workers apart from that `shadow`'s: the two lists must give one key \
             two different values, as `lane=live` and `lane=trial` do"
        )
    };
    for at in [0, 1] {
        assert_eq!(live(at, json!([])), apart(at, "[]"));
        assert_eq!(
            live(at, json!(["lane=trial"])),
            apart(at, r#"["lane=trial"]"#)
        );
        assert_eq!(live(at, json!(["lane"])), apart(at, r#"["lane"]"#));
        assert_eq!(live(at, json!(["zone=b"])), apart(at, r#"["zone=b"]"#));
    }
    let of_two = refused(|document| {
        document["bindings"][0]["shadow"] = json!({ "labels": ["zone=b", "lane=trial"] });
        document["bindings"][1]["labels"] = json!(["zone=b"]);
        document["bindings"][1]["shadow"]["labels"] = json!(["zone=c"]);
        document["view"]["labels"] = json!(["lane=live", "lane=trial", "zone=b", "zone=c"]);
    });
    let named = "bindings[1].labels = [\"zone=b\"] beside bindings[0].shadow.labels = [\"zone=b\", \"lane=trial\"] is not";
    assert!(of_two.starts_with(named), "{of_two}");

    let more = document(|document| {
        document["bindings"][0]["labels"] = json!(["zone=b", "lane=live"]);
        document["bindings"][1]["shadow"]["labels"] = json!(["lane", "lane=trial"]);
    });
    AppliedSpec::validate_in(&more, &sending(), &[]).expect("one key apart is enough");
}

#[test]
fn a_shadow_is_refused_beside_what_no_copy_follows() {
    let own = |field: &'static str, value: Value| {
        refused(move |document| document["bindings"][1][field] = value)
    };
    let matched = |field: &'static str, value: Value| {
        refused(move |document| document["bindings"][0]["match"][field] = value)
    };
    let not_here = |path: &str, what: &str| format!("bindings{path}: {what} is not in this build");
    let pair = refused(|document| {
        document["bindings"][1]["plan"] = json!("pd-pair");
        document["bindings"][1]["profile"] = json!({ "prefill": "live", "decode": "live" });
    });
    assert_eq!(
        pair,
        not_here("[1].shadow", "a `shadow` under a plan of several sides")
    );
    let canary = own("canary", json!({ "profile": "next", "percent": 5 }));
    assert_eq!(canary, not_here("[1].canary", "a canary beside a `shadow`"));
    assert_eq!(
        own("override", json!("allowed")),
        not_here(
            "[1].override",
            "a request that names its profile beside a `shadow`"
        )
    );
    for (field, value) in [
        ("tenant", json!("team")),
        ("header", json!({ "name": "x-team" })),
        ("priority", json!({ "min": 1 })),
        ("prompt_tokens", json!({ "min": 8 })),
        ("uncached_tokens", json!({ "min": 8 })),
    ] {
        assert_eq!(
            matched(field, value),
            not_here(
                "[0].match",
                "a match by more than the model in a document with a `shadow`"
            ),
            "{field}"
        );
    }
}

#[test]
fn a_shadows_own_fields_are_read_by_their_place() {
    let shadow = |field: &'static str, value: Value| {
        refused(move |document| document["bindings"][1]["shadow"][field] = value)
    };
    for percent in [0, 101] {
        assert_eq!(
            shadow("percent", json!(percent)),
            format!("bindings[1].shadow.percent = {percent} is not between 1 and 100")
        );
    }
    assert_eq!(
        refused(|document| document["bindings"][1]["shadow"] = json!({})),
        "bindings[1].shadow.percent = null is not a share from 1 to 100: a `shadow` with no \
         `labels` writes this, or `live_workers` where its binding has none either"
    );
    let live_workers = |shadow: Value| {
        refused(move |document| {
            document["bindings"][1]["labels"] = json!([]);
            document["bindings"][1]["shadow"] = shadow;
        })
    };
    assert_eq!(
        live_workers(json!({ "live_workers": 0 })),
        "bindings[1].shadow.live_workers = 0 is not 1 or more"
    );
    assert_eq!(
        live_workers(json!({ "live_workers": 1, "percent": 10 })),
        "bindings[1].shadow.live_workers = 1 is not written alone: a `shadow` has a `percent` or \
         `live_workers`"
    );
    assert_eq!(
        refused(|document| document["bindings"][1]["shadow"] = json!({ "live_workers": 1 })),
        "bindings[1].shadow.live_workers: a `shadow` with `live_workers` on a binding with \
         `labels` is not in this build"
    );
    assert_eq!(
        shadow("labels", json!(["lane=trial", "lane=next"])),
        "bindings[1].shadow.labels[1]: label \"lane=next\" is not in view.labels"
    );
    assert_eq!(
        shadow("labels", json!(["lane=trial", "lane=trial"])),
        "bindings[1].shadow.labels: \"lane=trial\" appears twice"
    );
    assert_eq!(
        shadow("labels", json!(["lane=live", "lane=trial"])),
        "bindings[1].shadow.labels = [\"lane=live\", \"lane=trial\"] is not a list that a worker \
         can carry whole: it has one value of a key"
    );
}

#[test]
fn a_shadow_with_no_labels_stands_on_a_binding_with_none() {
    let document = document(|document| {
        document["bindings"][0]["labels"] = json!([]);
        document["bindings"][1]["labels"] = json!([]);
        document["bindings"][1]["shadow"] = json!({ "percent": 10 });
    });
    AppliedSpec::validate_in(&document, &sending(), &[]).expect("the document validates");
    let mut whole = document.clone();
    let shadow = whole.bindings[1].shadow.as_mut().expect("a shadow");
    (shadow.percent, shadow.live_workers) = (None, Some(2));
    AppliedSpec::validate_in(&whole, &sending(), &[]).expect("the document validates");
    let same = whole.for_copies().map(|own| own.digest());
    assert_eq!(same, document.for_copies().map(|own| own.digest()));
    let copies = document.for_copies().expect("a binding has a shadow");
    assert!(copies.bindings.len() == 1 && copies.bindings[0].labels.is_empty());
    AppliedSpec::validate_in(&copies, &sending(), &[]).expect("the document validates");
}

#[test]
fn the_document_for_the_copies_holds_no_live_binding_and_no_admission() {
    let document = document(|document| {
        document["admissions"] =
            json!({ "held": { "rate_limits": [{ "requests_per_minute": 1 }] } });
        document["bindings"][1]["admission"] = json!("held");
        document["bindings"][1]["compare"] = json!("spare");
        document["profiles"]["spare"] = json!({ "pick": "random" });
        document["explain"] = json!({ "sample": 1 });
    });
    let copies = document.for_copies().expect("a binding has a shadow");
    let [binding] = &copies.bindings[..] else {
        panic!("{:?}", copies.bindings);
    };
    assert_eq!(binding.labels, ["lane=trial"]);
    assert_eq!(binding.profile, document.bindings[1].profile);
    assert_eq!(binding.matcher, document.bindings[1].matcher);
    assert!(binding.shadow.is_none() && binding.compare.is_none() && binding.admission.is_none());
    assert!(copies.admissions.is_empty() && copies.tenants.is_empty());
    assert_eq!((copies.explain.sample, copies.generation), (0, 7));
    AppliedSpec::validate_in(&copies, &sending(), &[]).expect("the document validates");

    let mut plain = document;
    plain.bindings[1].shadow = None;
    assert!(plain.for_copies().is_none());
}

#[test]
fn an_edit_that_no_copy_is_placed_by_leaves_their_document() {
    let sticky = |document: &mut Value| {
        document["view"]["routing_key"] = json!({ "sources": [{ "header": "x-team" }] });
        document["sessions"] = json!({ "sticky": { "assignment": "random" } });
        document["bindings"][1]["sessions"] = json!("sticky");
    };
    let digest = |edit: fn(&mut Value)| {
        let document = document(|document| {
            sticky(document);
            edit(document);
        });
        AppliedSpec::validate_in(&document, &sending(), &[]).expect("the document validates");
        let copies = document.for_copies().expect("a binding has a shadow");
        AppliedSpec::validate_in(&copies, &sending(), &[]).expect("the document validates");
        copies.digest().expect("a digest")
    };
    let first = digest(|_| {});
    let kept: [fn(&mut Value); 5] = [
        |document| document["bindings"][1]["shadow"]["percent"] = json!(1),
        |document| document["profiles"]["next"] = json!({ "pick": "random" }),
        |document| document["sessions"]["other"] = json!({ "assignment": "random" }),
        |document| document["tenants"]["second"] = json!({}),
        |document| {
            let live = document["bindings"][0].clone();
            document["profiles"]["third"] = json!({ "pick": "random" });
            document["bindings"].as_array_mut().unwrap().insert(0, live);
            document["bindings"][0]["match"]["model"] = json!("tiny-*");
            document["bindings"][0]["profile"] = json!("third");
        },
    ];
    for (at, edit) in kept.into_iter().enumerate() {
        assert_eq!(digest(edit), first, "edit {at}");
    }
    let read: [fn(&mut Value); 4] = [
        |document| document["bindings"][1]["shadow"]["labels"] = json!(["lane=trial", "zone=b"]),
        |document| document["profiles"]["live"] = json!({ "pick": "round-robin" }),
        |document| document["sessions"]["sticky"]["assignment"] = json!("min_load"),
        |document| document["bindings"][1]["match"] = json!({ "model": "large-*" }),
    ];
    for (at, edit) in read.into_iter().enumerate() {
        assert_ne!(digest(edit), first, "edit {at}");
    }
}

/// The first binding's profile and the second's each state a time of a send that a load limit of
/// their admission alone reads.
fn timed(document: &mut Value) {
    let limits = json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    document["admissions"] = json!({
        "first": { "load_limits": limits },
        "second": { "load_limits": limits }
    });
    document["bindings"][0]["admission"] = json!("first");
    document["bindings"][1]["admission"] = json!("second");
    document["profiles"]["next"]["sent_ttl_ms"] = json!(5_000);
    document["profiles"]["live"]["sent_report_delay_ms"] = json!(600_000);
}

#[test]
fn a_time_of_a_send_that_only_an_admission_read_stands_in_the_document_for_the_copies() {
    let document = document(timed);
    AppliedSpec::validate_in(&document, &sending(), &[]).expect("the document validates");
    let copies = document.for_copies().expect("a binding has a shadow");
    assert_eq!(copies.profiles["live"], document.profiles["live"]);
    AppliedSpec::validate_in(&copies, &sending(), &[]).expect("the document validates");
}

#[test]
fn no_text_says_that_a_document_is_for_the_copies() {
    let copies = document(timed)
        .for_copies()
        .expect("a binding has a shadow");
    let mut written = serde_json::to_value(&copies).expect("it writes");
    let read: PolicySpec = serde_json::from_value(written.clone()).expect("it reads");
    assert_ne!(read, copies);
    assert_ne!(read.digest().ok(), copies.digest().ok());
    let refused = AppliedSpec::validate_in(&read, &sending(), &[]);
    let refused = refused.expect_err("an operator's document").to_string();
    assert!(
        refused.starts_with("profiles.live.sent_report_delay_ms"),
        "{refused}"
    );

    written["for_copies"] = json!(true);
    let refused = serde_json::from_value::<PolicySpec>(written);
    let refused = refused.expect_err("no field of a document").to_string();
    assert!(
        refused.starts_with("unknown field `for_copies`"),
        "{refused}"
    );
}
