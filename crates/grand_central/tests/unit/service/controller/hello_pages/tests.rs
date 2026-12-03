//! How a `Hello`'s pages are read: what a `Hello` announces, what a page
//! may list, and what an assertion must say. The restore itself is held
//! where the words of a lease are (`lifecycle::tests::restored`), and the
//! frames' order on a stream where the session is (`session::tests`).

use tonic::{Code, Status};

use super::{asserted, Asserted, Pages, LEASES_MAX, STEP};
use crate::{
    engine::view::WorkerId,
    service::{proto, protocol::frame_ranges::MAX_REQUEST_ID},
    tracking::lease::LeaseId,
};

/// A `Hello` that counts `leases` and `pins`.
fn hello(leases: u32, pins: u32) -> proto::Hello {
    proto::Hello {
        lease_count: leases,
        pin_count: pins,
        ..proto::Hello::default()
    }
}

/// A single's lease under the controller's id `id`, as a gateway that
/// holds it asserts it: on worker 7 at rank 0, not yet dispatched.
pub(crate) fn single(id: u64) -> proto::LeaseAssertion {
    proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id,
            kind: proto::LeaseKind::Credit.into(),
            side: proto::Side::Single.into(),
            term: id >> LeaseId::MINTED_UNDER,
            origin: proto::LeaseOrigin::Controller.into(),
            ..proto::Lease::default()
        }),
        request_id: b"a request".to_vec(),
        worker_id: 7,
        ..proto::LeaseAssertion::default()
    }
}

/// The pages of a `Hello` of protocol 3 that counts `leases` and `pins`.
pub(crate) fn counted(leases: u32, pins: u32) -> Pages {
    let pages = Pages::counted(&hello(leases, pins), 3).expect("a count inside the bound");
    pages.expect("a Hello that counts takes pages")
}

/// One page of `leases`.
pub(crate) fn page(leases: Vec<proto::LeaseAssertion>, last: bool) -> proto::HelloPage {
    proto::HelloPage {
        leases,
        last,
        ..proto::HelloPage::default()
    }
}

/// The code and the words of a refusal.
fn refused<T: std::fmt::Debug>(read: Result<T, Status>) -> (Code, String) {
    let status = read.expect_err("a refusal");
    (status.code(), status.message().to_owned())
}

#[test]
fn a_hello_takes_pages_where_it_counts_a_lease_or_a_pin_on_protocol_3() {
    let takes = |hello: &proto::Hello, protocol| {
        let pages = Pages::counted(hello, protocol).expect("a count inside the bound");
        pages.is_some()
    };
    assert!(takes(&hello(1, 0), 3));
    assert!(takes(&hello(0, 1), 3));
    assert!(takes(&hello(LEASES_MAX, 0), 3), "the bound itself is taken");
    assert!(!takes(&hello(0, 0), 3), "a Hello that counts nothing");
    assert!(!takes(&hello(4, 4), 2), "a session of the protocol before");
    // An older session is asked nothing of its counts, past the bound too.
    assert!(!takes(&hello(LEASES_MAX + 1, 0), 2));
}

#[test]
fn a_hello_that_counts_past_the_bound_is_refused_before_a_page() {
    assert_eq!(LEASES_MAX, 65_536);
    // What a session keeps until the last page, at the bound: 6 MiB.
    assert_eq!(size_of::<Asserted>() * 65_536, 6 << 20);
    let past = Pages::counted(&hello(LEASES_MAX + 1, 0), 3);
    assert_eq!(
        refused(past),
        (
            Code::ResourceExhausted,
            "Hello counts 65537 leases and 0 pins: a Hello counts 65536 of each at most".to_owned()
        )
    );
    // A pin is read past and kept nowhere, and a page may list one alone:
    // the pins are bound as the leases are, so the pages are.
    let pins = Pages::counted(&hello(1, LEASES_MAX + 1), 3);
    assert_eq!(refused(pins).0, Code::ResourceExhausted);
    assert!(Pages::counted(&hello(LEASES_MAX, LEASES_MAX), 3)
        .expect("a Hello at both bounds")
        .is_some());
}

#[test]
fn a_page_lists_no_more_than_its_hello_counts_and_only_the_last_lists_nothing() {
    let mut pages = counted(2, 1);
    let three = page(vec![single(1), single(2), single(3)], false);
    assert_eq!(
        refused(pages.page(&three)),
        (
            Code::InvalidArgument,
            "HelloPage lists past its Hello's counts: 3 leases of 2 and 0 pins of 1".to_owned()
        )
    );
    let pins = proto::HelloPage {
        pins: vec![proto::Pin::default(); 2],
        ..proto::HelloPage::default()
    };
    assert_eq!(
        refused(pages.page(&pins)).1,
        "HelloPage lists past its Hello's counts: 0 leases of 2 and 2 pins of 1"
    );
    assert_eq!(
        refused(pages.page(&page(Vec::new(), false))),
        (
            Code::InvalidArgument,
            "HelloPage lists no lease and no pin and is not the last".to_owned()
        )
    );
    // A refused page left nothing behind: the counts are whole still.
    pages
        .page(&page(vec![single(1), single(2)], false))
        .expect("two of two");
    assert!(!pages.whole());
    assert_eq!(
        refused(pages.page(&page(vec![single(3)], true))).1,
        "HelloPage lists past its Hello's counts: 3 leases of 2 and 0 pins of 1"
    );
    // A page of pins alone is read past, and an empty one may be the last.
    let pin = proto::HelloPage {
        pins: vec![proto::Pin::default()],
        ..proto::HelloPage::default()
    };
    pages.page(&pin).expect("one pin of one");
    pages.page(&page(Vec::new(), true)).expect("the last page");
    assert!(pages.whole());
    assert_eq!(pages.leases(), 2);
    assert_eq!(pages.steps().map(<[_]>::len).collect::<Vec<_>>(), [2]);
}

/// Each field of an assertion that reads wrong is refused by its path,
/// with the place of the assertion in its page.
#[test]
fn an_assertion_that_reads_wrong_is_refused_by_its_fields_path() {
    type Turn = fn(&mut proto::LeaseAssertion);
    let wrong: [(Turn, &str); 9] = [
        (|said| said.lease = None, "lease is not stated"),
        (
            |said| said.lease.as_mut().expect("a lease").side = 0,
            "lease.side names none this version knows",
        ),
        (
            |said| said.lease.as_mut().expect("a lease").side = 77,
            "lease.side names none this version knows",
        ),
        (
            |said| said.lease.as_mut().expect("a lease").kind = 0,
            "lease.kind names none this version knows",
        ),
        (|said| said.dp_rank = 65_536, "dp_rank is past sixteen bits"),
        (
            |said| said.lease.as_mut().expect("a lease").id = 0,
            "lease.id is 0, which names none",
        ),
        (
            |said| said.worker_id = 0,
            "worker_id is 0, which names none",
        ),
        (
            |said| said.request_id = vec![b'r'; MAX_REQUEST_ID + 1],
            "request_id is longer than a request's id",
        ),
        (
            |said| said.lease.as_mut().expect("a lease").term = 9,
            "lease.term is not the term its id was minted under",
        ),
    ];
    for (turn, why) in wrong {
        let mut said = single(3 << LeaseId::MINTED_UNDER | 5);
        assert!(asserted(4, &said).expect("it reads").is_some());
        turn(&mut said);
        assert_eq!(
            refused(asserted(4, &said)),
            (Code::InvalidArgument, format!("HelloPage.leases[4].{why}"))
        );
        // The page that holds it is refused whole, and keeps none of it.
        let mut pages = counted(2, 0);
        let held = page(vec![single(1), said], true);
        assert_eq!(
            refused(pages.page(&held)).1,
            format!("HelloPage.leases[1].{why}")
        );
        assert_eq!((pages.leases(), pages.whole()), (0, false));
        assert_eq!(pages.steps().count(), 0);
    }
}

/// A lease this build does not restore is read, in its form too, and
/// counted among the listed: a side of a pair, an encode's lease, a chosen
/// side and a lease under a gateway's own id.
#[test]
fn a_lease_this_build_does_not_restore_is_read_and_left_out() {
    let sided = |side: proto::Side| {
        let mut said = single(11);
        said.lease.as_mut().expect("a lease").side = side.into();
        said
    };
    let chosen = proto::LeaseAssertion {
        chosen: true,
        ..single(12)
    };
    // A gateway's own id carries no term a controller minted it under.
    let own = single(1 << 63 | 13);
    let left_out = [
        sided(proto::Side::Prefill),
        sided(proto::Side::Decode),
        sided(proto::Side::Encode),
        chosen,
        own,
    ];
    for said in &left_out {
        assert!(asserted(0, said).expect("it reads").is_none(), "{said:?}");
    }
    let mut pages = counted(6, 0);
    let mut listed = left_out.to_vec();
    listed.push(single(14));
    pages.page(&page(listed, true)).expect("six of six");
    assert_eq!(pages.leases(), 6);
    assert_eq!(pages.steps().map(<[_]>::len).collect::<Vec<_>>(), [1]);
    // The form of such a lease is read all the same.
    let mut odd = sided(proto::Side::Prefill);
    odd.worker_id = 0;
    assert_eq!(
        refused(asserted(2, &odd)).1,
        "HelloPage.leases[2].worker_id is 0, which names none"
    );
}

/// What a page's assertion gives the record: the wire's fields, on the one
/// target it names. Of two assertions of one lease, one stands, and the
/// restore takes the leases a step at a time.
#[test]
fn the_listed_singles_stand_once_each_in_steps() {
    let mut said = single(5 << LeaseId::MINTED_UNDER | 9);
    said.dp_rank = 3;
    said.dispatched = true;
    said.age_ms = 12_345;
    let lease = said.lease.as_mut().expect("a lease");
    (lease.session_key, lease.tokens, lease.target_index) = (41, 100, 2);
    let read = asserted(0, &said).expect("it reads").expect("a single");
    assert_eq!(read.lease.id, LeaseId(5 << LeaseId::MINTED_UNDER | 9));
    assert_eq!(read.lease.booked, WorkerId(7));
    assert_eq!((read.lease.session.get(), read.lease.tokens), (41, 100));
    // The pick is the one target the page names: the index it had is not
    // kept.
    assert_eq!(read.lease.target_index, 0);
    assert_eq!((read.term, read.rank, read.dispatched), (5, 3, true));

    let many = u32::try_from(STEP).expect("a step fits") + 2;
    let mut pages = counted(many + 1, 0);
    let ids = (1..=u64::from(many)).rev().chain([7]);
    pages
        .page(&page(ids.map(single).collect(), true))
        .expect("the counted leases");
    assert_eq!(pages.leases(), many + 1, "the listed, twice-listed too");
    let steps: Vec<Vec<u64>> = pages
        .steps()
        .map(|step| step.iter().map(|single| single.lease.id.0).collect())
        .collect();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0], (1..=512).collect::<Vec<u64>>());
    assert_eq!(steps[1], [513, 514]);
}
