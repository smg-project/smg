use super::*;

/// An address is told without its userinfo and with every other byte as
/// registered. One with no userinfo is told as it is. One whose `@`
/// stands past the authority's end is told by the marker: no part of
/// what may be a userinfo is told.
#[test]
fn an_address_is_told_without_its_userinfo() {
    for (address, told) in [
        (
            "grpc://user:secret@10.0.0.5:8000",
            Some("grpc://10.0.0.5:8000"),
        ),
        (
            "https://user@host.example:8443/v1?x=1#top",
            Some("https://host.example:8443/v1?x=1#top"),
        ),
        ("user:secret@10.0.0.5:8000", Some("10.0.0.5:8000")),
        // An `@` inside the userinfo: the authority's last one ends it.
        (
            "grpc://us@er:se@cret@10.0.0.5:8000",
            Some("grpc://10.0.0.5:8000"),
        ),
        (
            "grpc+tls://user@10.0.0.5:8000",
            Some("grpc+tls://10.0.0.5:8000"),
        ),
        // A `://` behind the authority is no scheme's: the authority
        // starts at the address's first byte, and its userinfo goes.
        (
            "user:secret@10.0.0.5:8000/next/http://other",
            Some("10.0.0.5:8000/next/http://other"),
        ),
        (
            "user:secret@10.0.0.5:8000?next=http://other",
            Some("10.0.0.5:8000?next=http://other"),
        ),
        (
            "user:secret@10.0.0.5:8000#http://other",
            Some("10.0.0.5:8000#http://other"),
        ),
        (
            "grpc://user:secret@10.0.0.5:8000?next=http://other",
            Some("grpc://10.0.0.5:8000?next=http://other"),
        ),
        // No userinfo: every byte stays.
        ("grpc://10.0.0.5:8000", None),
        ("10.0.0.5:8000?next=http://other", None),
        ("http://[::1]:8000/v1?x=1", None),
        ("10.0.0.5:8000", None),
        ("1http://10.0.0.5:8000", None),
        ("", None),
        // A userinfo that holds a raw `/`, `?` or `#` reads like these,
        // and so does a path that holds an `@`.
        ("http://user:se/cret@10.0.0.5:8000", Some(UNPARSABLE)),
        ("http://user:se?cret@10.0.0.5:8000", Some(UNPARSABLE)),
        ("http://user:se#cret@10.0.0.5:8000", Some(UNPARSABLE)),
        ("http://10.0.0.5:8000/a@b", Some(UNPARSABLE)),
        // No scheme by its form stands before `://`: its `/` ends the
        // authority, and the `@` behind it stands past that end.
        ("user:se://cret@10.0.0.5:8000", Some(UNPARSABLE)),
        ("1http://user:secret@10.0.0.5:8000", Some(UNPARSABLE)),
    ] {
        assert_eq!(without_userinfo(address).as_deref(), told, "{address}");
    }
}

#[test]
fn a_ranked_row_keeps_its_rank_and_redacts_its_engine() {
    use crate::{engine::view::WorkerId, store::WorkerStatus};

    let now = Instant::now();
    let row_of = |key: &str, engine: &str, dp_rank: u16, dp_size: u16| WorkerRow {
        id: WorkerId(1),
        facts: WorkerFacts {
            key: key.to_owned(),
            engine: engine.to_owned(),
            dp_rank,
            dp_size,
            ..WorkerFacts::default()
        },
        status: WorkerStatus::Ready,
        overloaded: false,
        revision: 1,
        admitted_at: now,
        maker: Registrant::Control,
    };

    // A plain ranked row stays borrowed with its host, port and rank intact.
    let plain = row_of("grpc://engine-0:50051@2", "grpc://engine-0:50051", 2, 4);
    let clean = redacted(Cow::Borrowed(&plain), now);
    assert!(matches!(clean, Cow::Borrowed(_)));
    assert_eq!(clean.facts.key, "grpc://engine-0:50051@2");
    assert_eq!(clean.facts.engine, "grpc://engine-0:50051");

    // Userinfo is stripped from both engine and key while keeping the rank.
    let secret = row_of(
        "grpc://user:secret@engine-0:50051@2",
        "grpc://user:secret@engine-0:50051",
        2,
        4,
    );
    let clean = redacted(Cow::Borrowed(&secret), now);
    assert_eq!(clean.facts.key, "grpc://engine-0:50051@2");
    assert_eq!(clean.facts.engine, "grpc://engine-0:50051");

    // An unparsable engine marks both fields unparsable without appending a rank.
    let bad = row_of(
        "http://user:se/cret@engine-0:8000@1",
        "http://user:se/cret@engine-0:8000",
        1,
        2,
    );
    let clean = redacted(Cow::Borrowed(&bad), now);
    assert_eq!(clean.facts.key, UNPARSABLE);
    assert_eq!(clean.facts.engine, UNPARSABLE);

    // An unranked row with a numeric host still strips userinfo.
    let numeric = row_of("http://token@2130706433", "http://token@2130706433", 0, 1);
    let clean = redacted(Cow::Borrowed(&numeric), now);
    assert_eq!(clean.facts.key, "http://2130706433");
    assert_eq!(clean.facts.engine, "http://2130706433");
}
