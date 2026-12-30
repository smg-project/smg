use super::{HeaderRead, IssuedSession, PlaceRequest};
use crate::{
    document::{
        spec::{PolicySpec, MANUAL_SESSION_HEADER},
        AppliedSpec,
    },
    engine::{
        framework::pair_classes::PartnerClasses,
        in_process::{
            lists::PublishedList,
            pair::{PairAdmission, PairLists},
            single::tests::pool,
            WorkerLists,
        },
        view::WorkerId,
        InProcess,
    },
    stages::registry::StageRegistry,
};

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

#[test]
fn header_slice_lookup_matches_exact_name_only() {
    let headers = [(MANUAL_SESSION_HEADER, "val-1"), ("x-short", "val-2")];
    assert_eq!(headers.header(MANUAL_SESSION_HEADER), Some(&b"val-1"[..]));
    assert_eq!(headers.header("x-short"), Some(&b"val-2"[..]));
    assert_eq!(headers.header("X-smg-routing-key"), None);
    assert_eq!(headers.header("x-smg-routing-kez"), None);
    assert_eq!(headers.header("x-smg-routing-key-extra"), None);
    assert_eq!(headers.header("x-shor"), None);
}

const SESSION: &str = "x-session-id";

fn copying(percent: u8) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["lane=live","lane=trial"],"headers":["{SESSION}"],
                     "routing_key":{{"sources":[{{"header":"{SESSION}"}}]}}}},
            "profiles":{{"live":{{"pick":"random"}}}},
            "sessions":{{"sticky":{{"issue_session_id":true}}}},
            "bindings":[
              {{"plan":"pd-pair","match":{{"model":"small-*"}},"labels":["lane=live"],
                "profile":{{"prefill":"live","decode":"live"}}}},
              {{"match":{{"model":"tiny-*"}},"labels":["lane=live"],"profile":"live"}},
              {{"labels":["lane=live"],"profile":"live","sessions":"sticky",
                "shadow":[{{"labels":["lane=trial"],"percent":{percent}}}]}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy document")
}

fn engine(document: &PolicySpec) -> InProcess {
    let catalog = StageRegistry::builtin()
        .holding_labels()
        .issuing_session_ids()
        .sending_copies();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]);
    InProcess::new(spec.expect("the document validates"))
}

/// Whether `engine` asks for a copy of a single request for `m` with these headers.
fn copied(engine: &InProcess, headers: &dyn HeaderRead) -> bool {
    copied_with(engine, headers, None)
}

fn copied_with(
    engine: &InProcess,
    headers: &dyn HeaderRead,
    issued_session: Option<&IssuedSession<'_>>,
) -> bool {
    let list = PublishedList::new(pool(2));
    let request = PlaceRequest {
        headers,
        issued_session,
        ..PlaceRequest::of("m", WorkerLists::Single(list.lent()))
    };
    let copied = engine.copied_under(&request);
    let own = (2, vec![0]);
    assert!(copied.as_ref().is_none_or(|copied| *copied == own));
    copied.is_some()
}

#[test]
fn a_copy_is_asked_for_by_the_binding_that_takes_a_single_request() {
    let every = engine(&copying(100));
    let list = PublishedList::new(pool(2));
    let single = WorkerLists::Single(list.lent());
    let sent = |engine: &InProcess, model: &str, lists, attempt: u8, tried: &[WorkerId]| {
        engine.copied_under(&PlaceRequest {
            attempt,
            tried,
            ..PlaceRequest::of(model, lists)
        })
    };
    let copied = |engine: &InProcess, model: &str, lists| sent(engine, model, lists, 0, &[]);
    assert_eq!(copied(&every, "large-1", single), Some((2, vec![0])));
    assert_eq!(copied(&every, "tiny-1", single), None);
    // The pair's binding passes a single request on.
    assert_eq!(copied(&every, "small-1", single), Some((2, vec![0])));

    let classes = PartnerClasses::default();
    let pair = PairLists::of(list.lent(), list.lent(), &classes, &Open);
    for lists in [WorkerLists::Pair(pair), WorkerLists::None] {
        for model in ["large-1", "small-1"] {
            assert_eq!(copied(&every, model, lists), None, "{model} {lists:?}");
        }
    }
    // A tried worker that left the list since is counted by the attempt alone.
    for (attempt, tried) in [(0, &[WorkerId(1)][..]), (1, &[WorkerId(1)]), (1, &[])] {
        let retry = sent(&every, "large-1", single, attempt, tried);
        assert_eq!(
            retry, None,
            "attempt {attempt}, {tried:?}: its first send took the copy along"
        );
    }

    let plain = engine(&PolicySpec::preset("random").expect("a preset"));
    assert_eq!(copied(&plain, "large-1", single), None);
    let copies = copying(100)
        .for_copies()
        .next()
        .expect("a binding has a shadow");
    let copies = engine(&copies);
    assert_eq!(copied(&copies, "large-1", single), None, "a copy of a copy");
}

#[test]
fn a_share_copies_a_session_whole_or_not_at_all() {
    let quarter = engine(&copying(25));
    crate::same_seeds_each_run(0);
    let mut sessions = 0;
    for session in 0..400 {
        let key = format!("session-{session}");
        let headers = [(SESSION, key.as_str())];
        let first = copied(&quarter, &headers);
        sessions += u32::from(first);
        for _ in 0..4 {
            assert_eq!(copied(&quarter, &headers), first, "{key}");
        }
    }
    assert!((60..=140).contains(&sessions), "{sessions} of 400 sessions");

    let unkeyed = (0..400).filter(|_| copied(&quarter, &())).count();
    assert!(
        (60..=140).contains(&unkeyed),
        "{unkeyed} of 400 requests with no key"
    );
}

#[test]
fn a_session_the_host_issues_an_id_for_is_copied_from_its_first_request_on() {
    let half = engine(&copying(50));
    let mut sessions = 0;
    for request in 0..200 {
        let own = format!("request-{request}");
        let first = [("x-request-id", own.as_str())];
        let issued = IssuedSession::over(&first, "x-request-id");
        let on_the_first = copied_with(&half, &first, Some(&issued));
        let id = issued.id().expect("an id is issued").to_owned();
        let next = [(SESSION, id.as_str())];
        assert_eq!(copied(&half, &next), on_the_first, "{own}");
        sessions += u32::from(on_the_first);
    }
    assert!((60..=140).contains(&sessions), "{sessions} of 200 sessions");
}

#[test]
fn the_sets_of_a_shadow_share_one_draw() {
    let mut document = copying(10);
    document.view.labels.push("lane=next".to_owned());
    document.view.labels.push("lane=twin".to_owned());
    let own = document.bindings[2].shadow[0].clone();
    for (lane, percent) in [("lane=next", 30), ("lane=twin", 30)] {
        let mut set = own.clone();
        set.labels = vec![lane.to_owned()];
        set.percent = percent;
        document.bindings[2].shadow.push(set);
    }
    let engine = engine(&document);
    crate::same_seeds_each_run(0);
    let list = PublishedList::new(pool(2));
    let mut copies = [0; 3];
    for request in 0..600 {
        // Half of the requests have a routing key.
        let key = format!("session-{request}");
        let headers = [(SESSION, key.as_str())];
        let keyed: &dyn HeaderRead = if request % 2 == 0 { &headers } else { &() };
        let copied = engine.copied_under(&PlaceRequest {
            headers: keyed,
            ..PlaceRequest::of("m", WorkerLists::Single(list.lent()))
        });
        let Some((binding, sets)) = copied else {
            continue;
        };
        assert_eq!(binding, 2);
        assert!(
            sets == [1, 2] || sets == [0, 1, 2],
            "two sets with one share get the same requests, and a smaller share some of them: {sets:?}"
        );
        for set in sets {
            copies[set] += 1;
        }
    }
    assert!((130..=230).contains(&copies[1]), "{copies:?}");
    assert!((30..=95).contains(&copies[0]), "{copies:?}");
}
