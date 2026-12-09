//! The cases of a `refusal` block: the two places that write it, each of
//! its bounds at the path of its word, the one answer that the rate limits
//! of an admission give for one amount, and the word that a written block
//! asks of its host.

use serde_json::json;

use super::*;
use crate::document::{RefusalSpec, TenantSpec};

/// The path of the block of the one rate limit that [`limited`] writes.
const OF_LIMIT: &str = "admissions.held.rate_limits[0].refusal";

/// The path of the block of the scheduler that [`queued_under`] writes.
const OF_SCHEDULER: &str = "admissions.held.scheduler.refusal";

/// An admission that no binding names, whose one rate limit of 600
/// requests a minute writes `refusal`.
fn limited(refusal: Value) -> PolicySpec {
    let limit = json!({ "requests_per_minute": 600, "refusal": refusal });
    listing(json!({ "rate_limits": [limit] }))
}

/// The least admission, which no binding names, whose scheduler writes
/// `refusal`.
fn queued_under(refusal: Value) -> PolicySpec {
    listing(scheduled(json!({ "refusal": refusal })))
}

/// A rate limit and a scheduler each write the block, with a status, with
/// headers or with both, and the document writes each back as it was
/// written. A place that writes none answers by its own status. A block
/// with nothing in it reads as one left out, down to the document's bytes
/// and its digest.
#[test]
fn a_place_writes_its_block_and_is_written_back_as_written() {
    let block = json!({ "status": 529, "headers": { "x-busy": "queue", "x-team": "a b" } });
    let limit = limited(block.clone());
    assert!(limit.validate().is_ok());
    let stated = &limit.admissions["held"].rate_limits[0].refusal;
    assert_eq!(stated.status, Some(529));
    assert_eq!(stated.headers["x-busy"], "queue");
    assert_eq!(stated.status_or(RefusalSpec::RATE_LIMIT_STATUS), 529);
    let back = serde_json::to_value(&limit.admissions["held"]).expect("JSON");
    assert_eq!(back["rate_limits"][0]["refusal"], block);

    let scheduler = queued_under(block.clone());
    assert!(scheduler.validate().is_ok());
    let held = &scheduler.admissions["held"];
    let stated = &held.scheduler.as_ref().expect("a scheduler").refusal;
    assert_eq!(stated.status_or(RefusalSpec::SCHEDULER_STATUS), 529);
    let back = serde_json::to_value(held).expect("JSON");
    assert_eq!(back["scheduler"]["refusal"], block);

    // A status alone, and headers alone.
    for written in [
        json!({ "status": 400 }),
        json!({ "headers": { "x-busy": "1" } }),
    ] {
        assert!(limited(written.clone()).validate().is_ok(), "{written}");
        assert!(
            queued_under(written.clone()).validate().is_ok(),
            "{written}"
        );
    }

    // No block, and a block that states nothing: the place's own status,
    // and the bytes and the digest of the document that writes none.
    let plain = listing(least());
    let scheduler = plain.admissions["held"].scheduler.as_ref();
    let unwritten = &scheduler.expect("a scheduler").refusal;
    assert_eq!(*unwritten, RefusalSpec::default());
    assert_eq!(unwritten.status_or(RefusalSpec::SCHEDULER_STATUS), 503);
    assert_eq!(unwritten.status_or(RefusalSpec::RATE_LIMIT_STATUS), 429);
    let empty = queued_under(json!({}));
    assert!(empty.validate().is_ok());
    let bytes = |document: &PolicySpec| serde_json::to_string(document).expect("JSON");
    assert_eq!(bytes(&empty), bytes(&plain));
    let digest = |document: &PolicySpec| document.digest().expect("a digest").to_string();
    assert_eq!(digest(&empty), digest(&plain));

    // A word no block has is refused where the document is read.
    let unknown = json!({ "requests_per_minute": 1, "refusal": { "code": 429 } });
    let read = serde_json::from_value::<Admission>(json!({ "rate_limits": [unknown] }));
    assert!(read.is_err());
}

/// A block's status is a client's error or a server's: 400 and 599 are
/// taken, and a status outside them is refused at the word's own path, in
/// a rate limit and in a scheduler. One that is no status is refused where
/// the document is read.
#[test]
fn a_status_is_held_from_400_to_599_at_its_path() {
    for status in [400, 429, 503, 599] {
        let written = json!({ "status": status });
        assert!(limited(written.clone()).validate().is_ok(), "{status}");
        assert!(queued_under(written).validate().is_ok(), "{status}");
    }
    for status in [0, 200, 399, 600, 65535] {
        let written = json!({ "status": status });
        let told = bad(&format!("{OF_LIMIT}.status"), &status.to_string());
        assert_eq!(refused_field(&limited(written.clone())), told, "{status}");
        let told = bad(&format!("{OF_SCHEDULER}.status"), &status.to_string());
        assert_eq!(refused_field(&queued_under(written)), told, "{status}");
    }
    for written in [json!(65536), json!(-1), json!("429"), json!(429.5)] {
        let limit = json!({ "requests_per_minute": 1, "refusal": { "status": written } });
        let read = serde_json::from_value::<Admission>(json!({ "rate_limits": [limit] }));
        assert!(read.is_err(), "{written}");
    }
}

/// A block's headers: each name is a lowercase header name that the
/// answer's host does not write itself, and each text is printable ASCII
/// with no space at its start or its end. A text of no byte and a space
/// inside a text stand. A name is refused at the block's `headers`, and a
/// text at its own header. A block holds 64 headers at the most, and 8192
/// bytes of names and texts together.
#[test]
fn a_header_is_held_to_its_name_its_text_and_the_blocks_bounds() {
    let headers = |headers: Value| limited(json!({ "headers": headers }));
    let at = format!("{OF_LIMIT}.headers");
    let taken = json!({ "x-busy": "queue", "x-note": "", "x.a_b~1": "a b ~" });
    assert!(headers(taken).validate().is_ok());
    for name in ["X-Busy", "x busy", "x:busy", "", "x-b\u{e9}"] {
        let refused = refused_field(&headers(json!({ name: "1" })));
        assert_eq!(refused, bad(&at, name), "{name:?}");
    }
    // The retry hint, the headers of the answer's body, and those of its
    // connection: eleven names.
    assert_eq!(RefusalSpec::KEPT_HEADERS.len(), 11);
    for &name in RefusalSpec::KEPT_HEADERS {
        let refused = refused_field(&headers(json!({ name: "1" })));
        assert_eq!(refused, bad(&at, name), "{name}");
    }
    // A byte outside printable ASCII, then a space at either end: such a
    // field's value is malformed where the answer leaves over HTTP/2.
    for text in [
        "a\nb",
        "a\tb",
        "caf\u{e9}",
        "\u{7f}",
        " queue",
        "queue ",
        " ",
    ] {
        let refused = refused_field(&headers(json!({ "x-busy": text })));
        let told = bad(&format!("{at}.x-busy"), &format!("{text:?}"));
        assert_eq!(refused, told, "{text:?}");
    }
    // The scheduler's block is held at its own path.
    let kept = queued_under(json!({ "headers": { "retry-after": "5" } }));
    let told = bad(&format!("{OF_SCHEDULER}.headers"), "retry-after");
    assert_eq!(refused_field(&kept), told);

    let many = |count: usize| {
        let named = (0..count).map(|at| (format!("x-{at}"), json!("1")));
        headers(Value::Object(named.collect()))
    };
    assert!(many(64).validate().is_ok());
    assert_eq!(refused_field(&many(65)), bad(&at, "65 headers"));
    // One header whose name and text hold 8192 bytes together, and one
    // byte more.
    let long = |bytes: usize| headers(json!({ "x-long": "a".repeat(bytes - "x-long".len()) }));
    assert!(long(8192).validate().is_ok());
    assert_eq!(refused_field(&long(8193)), bad(&at, "8193 bytes"));
}

/// A header's name written twice is refused where the document is read,
/// in JSON and in YAML: the map of the standard library would keep the
/// last text and say nothing.
#[test]
fn a_header_written_twice_is_refused_where_the_document_is_read() {
    let twice = r#"{ "status": 429, "headers": { "x-busy": "a", "x-busy": "b" } }"#;
    assert!(serde_json::from_str::<RefusalSpec>(twice).is_err());
    let twice = "status: 429\nheaders:\n  x-busy: a\n  x-busy: b\n";
    assert!(serde_yaml::from_str::<RefusalSpec>(twice).is_err());
    let once = r#"{ "headers": { "x-busy": "a", "x-team": "b" } }"#;
    let read = serde_json::from_str::<RefusalSpec>(once).expect("each name once");
    assert_eq!(read.headers.len(), 2);
}

/// The rate limits of one admission that state one amount answer alike: a
/// refusal is answered by the amount it names, whoever's budget had no
/// room. A later limit that states an amount of an earlier one and answers
/// apart is refused at its own block, and the refusal names the earlier
/// limit and the amount. An answer is the block as it reads: a status left
/// out is the place's own, so a block that writes 429 and one that writes
/// none answer alike. Limits that share no amount each write their own. An
/// amount that a tenant's entry under a limit writes is that limit's too:
/// the limit refuses that tenant by it.
#[test]
fn the_limits_of_one_admission_answer_alike_by_amount() {
    let limits = |limits: Value| listing(json!({ "rate_limits": limits }));
    let busy = json!({ "status": 529 });
    let alike = limits(json!([
        { "requests_per_minute": 600, "refusal": busy },
        { "requests_per_minute": 6000, "refusal": busy },
    ]));
    assert!(alike.validate().is_ok());
    let own = limits(json!([
        { "requests_per_minute": 600, "refusal": { "status": 429 } },
        { "requests_per_minute": 6000 },
    ]));
    assert!(own.validate().is_ok());
    let apart = limits(json!([
        { "requests_per_minute": 600, "refusal": busy },
        { "tokens_per_minute": 6000 },
    ]));
    assert!(apart.validate().is_ok());

    let third = limits(json!([
        { "requests_per_minute": 600, "tokens_per_minute": 1000 },
        { "output_tokens_per_minute": 10, "refusal": busy },
        { "tokens_per_minute": 6000, "refusal": busy },
    ]));
    let told = "another answer than that of rate_limits[0], and both state tokens_per_minute";
    let at = "admissions.held.rate_limits[2].refusal";
    assert_eq!(refused_field(&third), bad(at, told));

    // A header parts two answers as a status does.
    let headed = json!({ "headers": { "x-busy": "1" } });
    let second = limits(json!([
        { "requests_per_minute": 600, "refusal": headed },
        { "requests_per_minute": 6000 },
    ]));
    let told = "another answer than that of rate_limits[0], and both state requests_per_minute";
    let at = "admissions.held.rate_limits[1].refusal";
    assert_eq!(refused_field(&second), bad(at, told));

    // The first limit writes no tokens of its own, and its entry for the
    // tenant `gold` does: it refuses that tenant by its tokens, so it is
    // held to the answer of the second, which states them for all.
    let entry = json!({ "gold": { "tokens_per_minute": 100 } });
    let named = |first: Value| {
        let mut document = limits(json!([first, { "tokens_per_minute": 6000 }]));
        document
            .tenants
            .insert("gold".to_owned(), TenantSpec::default());
        document
    };
    let unlike = named(json!({ "requests_per_minute": 600, "refusal": busy, "tenants": entry }));
    let told = "another answer than that of rate_limits[0], and both state tokens_per_minute";
    assert_eq!(refused_field(&unlike), bad(at, told));
    let like = named(json!({ "requests_per_minute": 600, "tenants": entry }));
    assert!(like.validate().is_ok());
}

/// A written block is its host's to answer by. Under a host that does not
/// say so on its catalog, a document whose admission that is on writes a
/// block is refused at the block's path, as what the build lacks there:
/// the first rate limit that writes one, ahead of the scheduler. A host
/// that says the word takes the document. An admission that is off asks
/// no word, and neither does one that writes no block.
#[cfg(feature = "in-process")]
#[test]
fn a_written_block_of_an_admission_that_is_on_asks_its_hosts_word() {
    let silent = || {
        let stated = StageRegistry::builtin().stating_priorities();
        stated.stating_tenants()
    };
    let answers = silent().answering_refusal_blocks();
    let lacks = |path: &str| SpecError::NotInBuild {
        path: path.to_owned(),
        what: BLOCK_WITH_NO_ANSWER,
    };
    let busy = json!({ "status": 529 });
    let limit = json!({ "requests_per_minute": 600, "refusal": busy });
    let by_limit = holding(admission(json!({ "rate_limits": [limit] })));
    let by_scheduler = holding(scheduled(json!({ "refusal": busy })));
    let mut by_both = by_limit.clone();
    let held = by_both.admissions.get_mut("held").expect("the admission");
    held.scheduler = by_scheduler.admissions["held"].scheduler.clone();

    let of_limit = lacks("admissions.held.rate_limits[0].refusal");
    refused_where_built(&by_limit, &silent(), &of_limit);
    refused_where_built(&by_both, &silent(), &of_limit);
    let of_scheduler = lacks("admissions.held.scheduler.refusal");
    refused_where_built(&by_scheduler, &silent(), &of_scheduler);
    for document in [&by_limit, &by_scheduler, &by_both] {
        assert!(taken_where_built(document, &answers));
    }
    // The second limit's block is named at its own place.
    let second = json!([{ "requests_per_minute": 600 }, {
        "tokens_per_minute": 6000, "refusal": busy,
    }]);
    let second = holding(admission(json!({ "rate_limits": second })));
    let told = lacks("admissions.held.rate_limits[1].refusal");
    refused_where_built(&second, &silent(), &told);

    // An admission that is off asks nothing of a host, and one that
    // writes no block asks no such word.
    assert!(limited(busy.clone()).validate_in(&silent(), &[]).is_ok());
    assert!(queued_under(busy).validate_in(&silent(), &[]).is_ok());
    assert!(taken_where_built(&holding(least()), &silent()));
}
