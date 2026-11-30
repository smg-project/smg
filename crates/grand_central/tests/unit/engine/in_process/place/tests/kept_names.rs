//! The cases of how the engine's own call reads a request's headers: by
//! the names its document keeps parsed, and the header a routing value came
//! from once a request.

use super::*;

/// The header the cases' own document takes its routing value from.
const KEY: &str = "x-conversation";

/// A host's own reader of headers as pairs. It answers by a name's text
/// alone, as a reader written before the engine kept a document's names
/// parsed does, and notes each name it is asked.
struct Noted<'a> {
    carried: &'a [(&'a str, &'a [u8])],
    asked: RefCell<Vec<String>>,
}

impl<'a> Noted<'a> {
    fn of(carried: &'a [(&'a str, &'a [u8])]) -> Self {
        let asked = RefCell::default();
        Self { carried, asked }
    }

    /// How many times the header `name` was asked.
    fn reads(&self, name: &str) -> usize {
        let asked = self.asked.borrow();
        asked.iter().filter(|asked| *asked == name).count()
    }
}

impl HeaderRead for Noted<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        self.asked.borrow_mut().push(name.to_owned());
        let (_, value) = self.carried.iter().find(|(held, _)| *held == name)?;
        Some(value)
    }
}

/// A document whose binding takes its routing value from [`KEY`], then a
/// client's value from `x-client`. Its view lists `x-tier` and then
/// [`KEY`]. The lineage suffixes stay on the value or leave it.
fn shown(strip_lineage: bool) -> InProcess {
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.view.headers = vec!["x-tier".to_owned(), KEY.to_owned()];
    let header = |name: &str, client| KeySourceSpec {
        header: Some(name.to_owned()),
        client,
        ..KeySourceSpec::default()
    };
    document.bindings[0].routing_key = Some(RoutingKeySpec {
        sources: vec![header(KEY, false), header("x-client", true)],
        strip_lineage,
    });
    engine_of(&document)
}

/// What a request is made as: its routing value in the clear, its client's
/// key, and the headers its view shows a stage, each by its place in the
/// view.
type MadeAs = (Option<String>, u64, Vec<(u8, String)>);

/// What the request of `headers` is made as under `engine`.
fn made_as(engine: &InProcess, headers: &dyn HeaderRead) -> MadeAs {
    let request = PlaceRequest {
        headers,
        ..PlaceRequest::of(MODEL, WorkerLists::None)
    };
    let made = Made::new(engine, &request, &[]);
    let facts = made.make(engine.standing_spec()).facts;
    let shown = facts.headers.iter();
    let shown = shown.map(|header| (header.name, header.value.to_owned()));
    let key = facts.session_key.plain.map(str::to_owned);
    (key, facts.client_key, shown.collect())
}

/// The header a request's routing value came from is read once a request
/// where the view lists it too: the key's text states the header to a
/// stage. So it is with the maker's word asked ahead of the making, and
/// with no word asked. Every other header of the view is read once.
#[test]
fn the_header_a_routing_value_came_from_is_read_once_a_request() {
    let engine = shown(false);
    let spec = engine.standing_spec();
    let carried: [(&str, &[u8]); 2] = [(KEY, b"talk-7"), ("x-tier", b"gold")];
    for asked_ahead in [false, true] {
        let headers = Noted::of(&carried);
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::None)
        };
        let made = Made::new(&engine, &request, &[]);
        if asked_ahead {
            assert!(made.states_session_key(spec));
        }
        let facts = made.make(spec).facts;
        assert_eq!(facts.session_key.plain, Some("talk-7"));
        let tier = Header {
            name: 0,
            value: "gold",
        };
        let key = Header {
            name: 1,
            value: "talk-7",
        };
        assert_eq!(facts.headers, [tier, key]);
        assert_eq!(headers.reads(KEY), 1, "asked ahead: {asked_ahead}");
        assert_eq!(headers.reads("x-tier"), 1, "asked ahead: {asked_ahead}");
    }
}

/// The view's entry of the header a routing value came from is that
/// header's value, byte for byte. The key's text states it where the text
/// is the header's whole value. Where a lineage suffix left the key, the
/// header is read for its entry. A value that is no text hands no key and
/// has no entry, as under any header.
#[test]
fn the_views_entry_of_the_keys_header_is_the_headers_value() {
    let (whole, cut) = (shown(false), shown(true));
    let carried: [(&str, &[u8]); 1] = [(KEY, b"conv_t2_r1")];
    let entry = vec![(1, "conv_t2_r1".to_owned())];

    let headers = Noted::of(&carried);
    let made = made_as(&whole, &headers);
    assert_eq!(made, (Some("conv_t2_r1".to_owned()), 0, entry.clone()));
    assert_eq!(headers.reads(KEY), 1, "the key's text is the whole value");

    let headers = Noted::of(&carried);
    let made = made_as(&cut, &headers);
    assert_eq!(made, (Some("conv".to_owned()), 0, entry));
    assert_eq!(headers.reads(KEY), 2, "the header is read for its entry");

    let bytes: [(&str, &[u8]); 1] = [(KEY, &[0xFF, 0xFE])];
    for engine in [&whole, &cut] {
        let headers = Noted::of(&bytes);
        assert_eq!(made_as(engine, &headers), (None, 0, Vec::new()));
        assert_eq!(headers.reads(KEY), 2, "passed over twice, as before");
    }
}

/// A reader that provides [`HeaderRead::header`] alone is asked each of
/// the document's names by its text, as the document writes it, and no
/// other. Its request is made as an HTTP server's map of the same headers
/// makes it: the routing value, the client's value, the view's headers
/// and the worker a request names.
#[test]
fn a_reader_that_answers_by_text_alone_is_asked_as_the_document_writes() {
    let engine = shown(false);
    let map_of = |pairs: &[(&'static str, &'static str)]| {
        let mut map = HeaderMap::new();
        for &(name, value) in pairs {
            let name = HeaderName::from_static(name);
            map.insert(name, HeaderValue::from_static(value));
        }
        map
    };
    let keyed = [
        (KEY, "talk-7"),
        ("x-client", "10.0.0.7"),
        ("x-tier", "gold"),
    ];
    let by_text = made_as(&engine, &keyed);
    assert_eq!(by_text.0.as_deref(), Some("talk-7"));
    assert_eq!(by_text, made_as(&engine, &map_of(&keyed)));
    let client = [("x-client", "10.0.0.7"), ("x-tier", "gold")];
    let by_text = made_as(&engine, &client);
    assert_eq!(by_text.1, fingerprint(b"10.0.0.7"));
    assert_eq!(by_text, made_as(&engine, &map_of(&client)));

    let carried: [(&str, &[u8]); 2] = [(KEY, b"talk-7"), ("x-tier", b"gold")];
    let headers = Noted::of(&carried);
    made_as(&engine, &headers);
    assert_eq!(*headers.asked.borrow(), [KEY, "x-tier"]);
    let carried: [(&str, &[u8]); 1] = [("x-tier", b"gold")];
    let headers = Noted::of(&carried);
    made_as(&engine, &headers);
    assert_eq!(*headers.asked.borrow(), [KEY, "x-client", "x-tier", KEY]);

    // The header a request names its worker by, under the stock ring.
    let ring = hosted(preset("consistent_hashing"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |headers: &dyn HeaderRead| {
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        Arc::clone(&ring.place(&request).expect("a placement").worker)
    };
    let named = [(target::TARGET, "2")];
    assert!(Arc::ptr_eq(&placed(&named), &list[2]));
    assert!(Arc::ptr_eq(&placed(&map_of(&named)), &list[2]));
    let carried: [(&str, &[u8]); 1] = [(target::TARGET, b"2")];
    let headers = Noted::of(&carried);
    assert!(Arc::ptr_eq(&placed(&headers), &list[2]));
    assert_eq!(headers.reads(target::TARGET), 1);
}

/// A document may write a name longer than an HTTP server's map of
/// headers holds. The engine keeps no parsed form of it and asks the
/// request's reader by the name's text, as before: the header hands the
/// routing value and is shown to a stage.
#[test]
fn a_name_no_map_of_headers_holds_is_read_by_its_text() {
    let long = "x".repeat(usize::from(u16::MAX) + 1);
    let parsed = HeaderName::from_bytes(long.as_bytes());
    assert!(parsed.is_err(), "no map of headers holds the name");
    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.view.headers = vec![long.clone()];
    document.bindings[0].routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            header: Some(long.clone()),
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
    let engine = engine_of(&document);
    let carried: [(&str, &[u8]); 1] = [(long.as_str(), b"talk-7")];
    let headers = Noted::of(&carried);
    let entry = vec![(0, "talk-7".to_owned())];
    let made = made_as(&engine, &headers);
    assert_eq!(made, (Some("talk-7".to_owned()), 0, entry));
    assert_eq!(*headers.asked.borrow(), [long.as_str()]);
}

/// An HTTP server's map of headers answers by a parsed name as it answers
/// by that name's text: the value, the first value where a name stands
/// twice, a value that is no text as its bytes, and nothing for a name it
/// does not hold.
#[test]
fn a_map_of_headers_answers_by_a_parsed_name_as_by_its_text() {
    let mut map = HeaderMap::new();
    let name = HeaderName::from_static(KEY);
    map.append(name.clone(), HeaderValue::from_static("talk-7"));
    map.append(name.clone(), HeaderValue::from_static("talk-9"));
    let bytes = HeaderValue::from_bytes(&[0xFF, 0xFE]).expect("a header's value");
    let tier = HeaderName::from_static("x-tier");
    map.insert(tier.clone(), bytes);
    let absent = HeaderName::from_static("x-client");
    for (name, value) in [
        (&name, Some(&b"talk-7"[..])),
        (&tier, Some(&[0xFF, 0xFE][..])),
        (&absent, None),
    ] {
        assert_eq!(map.header_by(name), value, "{name}");
        assert_eq!(map.header(name.as_str()), value, "{name}");
    }
}

/// A request that carries no header answers a parsed name as it answers
/// that name's text: with nothing.
#[test]
fn a_request_with_no_header_answers_a_parsed_name_with_nothing() {
    let name = HeaderName::from_static(KEY);
    assert_eq!(().header_by(&name), None);
    assert_eq!(().header(name.as_str()), None);
}
