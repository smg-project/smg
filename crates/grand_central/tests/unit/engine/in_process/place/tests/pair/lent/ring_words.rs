//! With separate position lists, each side gets the positions its profile would get alone.
//! If both lists are empty the request carries no ring. Each side with positions walks the
//! shared ring from its own start, as in `model_gateway/src/routers/common/placement.rs`.
//! Plain rings use key text or fall back to the client value. Prefix rings use a routing
//! header's value as the sole head, sharing one lookup across depths. Otherwise each depth
//! uses its own prompt heads, even with a client value or request ID. Rebuilding within one
//! ask reuses the positions.

use super::*;

/// `Lent` rotates the key fingerprint for a text head so the tests can distinguish the lookups.
#[derive(Debug)]
pub(super) struct Told {
    pub(super) ring: Lent,
    pub(super) heads: bool,
    pub(super) asked: Mutex<Vec<String>>,
}

impl LentRing for Told {
    fn position(&self, key: &str) -> u64 {
        self.asked.lock().push(format!("key {key}"));
        self.ring.position(key)
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        self.asked.lock().push(format!("head {head:?}"));
        self.ring.head_position(head).filter(|_| self.heads)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.ring.walk(position, take);
    }
}

/// Ring present, prefill positions, then any separate decode positions.
type Stated = (bool, Vec<u64>, Option<Vec<u64>>);

pub(super) fn pair(prefill: &str, decode: &str) -> PolicySpec {
    PolicySpec::pair_presets(prefill, decode).expect("the pair presets")
}

fn prefix_at_128() -> ScoreStage {
    ScoreStage::ConsistentHash(ConsistentHashParams {
        prefix_tokens: Some(128),
        ..ConsistentHashParams::default()
    })
}

/// Two prefix forms of two depths: 256 tokens ahead of 128.
pub(super) fn two_depths() -> PolicySpec {
    let mut document = pair("prefix_hash", "prefix_hash");
    let decode = document.profiles.get_mut("decode").expect("the side");
    decode.score[0] = prefix_at_128().into();
    document
}

fn stated(
    document: &PolicySpec,
    headers: &dyn HeaderRead,
    tokens: Option<&[u32]>,
    heads: bool,
) -> (Stated, Vec<String>) {
    stated_by_id(document, headers, None, tokens, heads)
}

fn stated_by_id(
    document: &PolicySpec,
    headers: &dyn HeaderRead,
    request_id: Option<&str>,
    tokens: Option<&[u32]>,
    heads: bool,
) -> (Stated, Vec<String>) {
    let engine = engine_of(document);
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let ring = Told {
        ring: Lent(Vec::new()),
        heads,
        asked: Mutex::default(),
    };
    let request = PlaceRequest {
        headers,
        request_id,
        prompt: Prompt {
            tokens,
            ..Prompt::NONE
        },
        ring: Some(&ring),
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let made = Made::new(&engine, &request, &[]);
    let read = || {
        let facts = made.make(engine.standing_spec()).facts;
        let decode = facts.decode_ring_positions.map(<[u64]>::to_vec);
        (facts.ring.is_some(), facts.ring_positions.to_vec(), decode)
    };
    let first = read();
    let asked = ring.asked.lock().clone();
    assert_eq!(read(), first, "a second making");
    assert_eq!(*ring.asked.lock(), asked, "a second making asks nothing");
    (first, asked)
}

#[test]
fn each_side_of_a_pair_of_two_ring_words_is_stated_its_own_places() {
    let recipes = Lent(Vec::new());
    let text = |key: &str| recipes.position(key);
    let head = |head: Head<'_>| recipes.head_position(head).expect("a head's place");
    let ids: Vec<u32> = (0..300).collect();
    let (deep, shallow) = (Head::Tokens(&ids[..256]), Head::Tokens(&ids[..128]));
    let keyed = [("x-smg-routing-key", "conv-1")];
    let client = [("x-forwarded-for", "10.0.0.1")];
    let (ringed, prefixed) = ("consistent_hashing", "prefix_hash");
    let lent = |prefill: Vec<u64>, decode: Vec<u64>| (true, prefill, Some(decode));
    let told = |asks: &[&str]| asks.iter().map(|ask| (*ask).to_owned()).collect::<Vec<_>>();

    let both = told(&["head Text(6)", "key conv-1"]);
    let (key, led) = (text("conv-1"), head(Head::Text("conv-1")));
    assert_ne!(key, led, "one text, two places");
    let two_forms = stated(&pair(ringed, prefixed), &keyed, Some(&ids), true);
    assert_eq!(two_forms, (lent(vec![key], vec![led]), both.clone()));
    let reversed = stated(&pair(prefixed, ringed), &keyed, Some(&ids), true);
    assert_eq!(reversed, (lent(vec![led], vec![key]), both));

    let both = told(&["key 10.0.0.1", "head Tokens(256)"]);
    let (key, cut) = (text("10.0.0.1"), head(deep));
    let two_forms = stated(&pair(ringed, prefixed), &client, Some(&ids), true);
    assert_eq!(two_forms, (lent(vec![key], vec![cut]), both.clone()));
    let reversed = stated(&pair(prefixed, ringed), &client, Some(&ids), true);
    assert_eq!(reversed, (lent(vec![cut], vec![key]), both));

    // When the ID supplies the key, lineage stripping removes its turn suffix.
    let by_id = |prefill: &str, decode: &str| {
        let mut document = pair(prefill, decode);
        let header = KeySourceSpec {
            header: Some("x-smg-routing-key".to_owned()),
            ..KeySourceSpec::default()
        };
        let rid = KeySourceSpec {
            rid: true,
            ..KeySourceSpec::default()
        };
        document.view.routing_key = Some(RoutingKeySpec {
            sources: vec![header, rid],
            strip_lineage: true,
        });
        document
    };
    let (id, both) = (Some("conv-2_t1"), told(&["key conv-2", "head Tokens(256)"]));
    let key = text("conv-2");
    let two_forms = stated_by_id(&by_id(ringed, prefixed), &(), id, Some(&ids), true);
    assert_eq!(two_forms, (lent(vec![key], vec![cut]), both.clone()));
    let reversed = stated_by_id(&by_id(prefixed, ringed), &(), id, Some(&ids), true);
    assert_eq!(reversed, (lent(vec![cut], vec![key]), both));

    let alone = stated(&pair(ringed, prefixed), &(), Some(&ids), true);
    assert_eq!(
        alone,
        (lent(vec![], vec![cut]), told(&["head Tokens(256)"]))
    );

    let both = told(&["head Tokens(256)", "head Tokens(128)"]);
    let depths = stated(&two_depths(), &(), Some(&ids), true);
    assert_eq!(depths, (lent(vec![cut], vec![head(shallow)]), both));
    let depths = stated(&two_depths(), &keyed, Some(&ids), true);
    assert_eq!(
        depths,
        (lent(vec![led], vec![led]), told(&["head Text(6)"]))
    );

    let nothing = stated(&pair(ringed, prefixed), &(), None, true);
    assert_eq!(nothing, ((false, vec![], None), told(&[])));
}

/// Mixing both forms within one profile leaves only the other side's positions here.
#[test]
fn a_side_that_reads_the_ring_by_two_words_itself_is_stated_nothing() {
    let key = Lent(Vec::new()).position("conv-1");
    let keyed = [("x-smg-routing-key", "conv-1")];
    let mixed = |side: &str| {
        let mut document = pair("consistent_hashing", "consistent_hashing");
        let profile = document.profiles.get_mut(side).expect("the side");
        profile.score = vec!["consistent-hash".into(), prefix_at_128().into()];
        document
    };
    let asked = vec!["key conv-1".to_owned()];
    let prefill = stated(&mixed("prefill"), &keyed, None, true);
    assert_eq!(prefill, ((true, vec![], Some(vec![key])), asked.clone()));
    let decode = stated(&mixed("decode"), &keyed, None, true);
    assert_eq!(decode, ((true, vec![key], Some(vec![])), asked));
}

/// This lender rejects all heads. One probe covers both depths. Plain keys still get positions.
#[test]
fn a_lender_that_places_no_head_leaves_the_other_sides_place() {
    let key = Lent(Vec::new()).position("conv-1");
    let ids: Vec<u32> = (0..300).collect();
    let keyed = [("x-smg-routing-key", "conv-1")];
    let (ringed, prefixed) = ("consistent_hashing", "prefix_hash");
    let both = vec!["head Text(6)".to_owned(), "key conv-1".to_owned()];
    let two_forms = stated(&pair(ringed, prefixed), &keyed, None, false);
    assert_eq!(two_forms, ((true, vec![key], Some(vec![])), both.clone()));
    let reversed = stated(&pair(prefixed, ringed), &keyed, None, false);
    assert_eq!(reversed, ((true, vec![], Some(vec![key])), both));
    let depths = stated(&two_depths(), &(), Some(&ids), false);
    let once = vec!["head Tokens(256)".to_owned()];
    assert_eq!(depths, ((false, vec![], None), once));
}

/// The decode walk restarts at its own position and takes the next decode past the refused one.
#[test]
fn a_pair_of_two_ring_words_is_placed_from_each_sides_own_place() {
    let (ringed, prefixed) = ("consistent_hashing", "prefix_hash");
    for (prefill, decode) in [(ringed, prefixed), (prefixed, ringed)] {
        let mut document = pair(prefill, decode);
        document.plans.pd_pair.decode = DecodePick::AfterPrefill;
        let engine = hosted(engine_of(&document));
        let lists = Lists::of(3, 3);
        let classes = lists.every();
        let order = [
            (false, 1),
            (true, 2),
            (false, 0),
            (true, 0),
            (true, 1),
            (false, 2),
        ];
        let address = |&(prefill, at): &(bool, usize)| {
            let list = if prefill {
                &lists.prefills
            } else {
                &lists.decodes
            };
            list[at].url().to_owned()
        };
        let ring = Lent(order.iter().map(address).collect());
        let along = |start: u64, prefill: bool| -> Vec<usize> {
            let walk = order.iter().cycle().skip((start % 6) as usize).take(6);
            let side = walk.filter(|side| side.0 == prefill);
            side.map(|side| side.1).collect()
        };
        let places = |key: &str| {
            let text = ring.position(key);
            let head = ring.head_position(Head::Text(key)).expect("a head's place");
            if prefill == ringed {
                (text, head)
            } else {
                (head, text)
            }
        };
        // Either shared start changes the pair. The prefill start also changes the next decode.
        let telling = |key: &String| {
            let (prefill_at, decode_at) = places(key);
            let own = (along(prefill_at, true)[0], along(decode_at, false)[0]);
            let one = |at: u64| (along(at, true)[0], along(at, false)[0]);
            let next = |at: u64| along(at, false).into_iter().find(|&decode| decode != own.1);
            own != one(prefill_at) && own != one(decode_at) && next(decode_at) != next(prefill_at)
        };
        let key = (0..256).map(|at| format!("conv-{at}")).find(telling);
        let key = key.expect("a key whose two places tell the sides apart");
        let (prefill_at, decode_at) = places(&key);
        let decodes = along(decode_at, false);

        let headers = [("x-smg-routing-key", key.as_str())];
        let refused = Cell::new(None);
        let admits = |worker: &dyn Worker| Some(worker_id(worker)) != refused.get();
        let request = PlaceRequest {
            headers: &headers,
            ring: Some(&ring),
            decode_again: true,
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let mut placement = engine.place(&request).expect("a placement");
        let own = (along(prefill_at, true)[0], decodes[0]);
        assert_eq!(lists.places(&placement), own, "{prefill}, {decode}");
        placement.sent(Side::Prefill);
        refused.set(Some(lists.decode_id(decodes[0])));
        assert_eq!(placement.decode_again(&request), Ok(()));
        let again = (own.0, decodes[1]);
        assert_eq!(lists.places(&placement), again, "{prefill}, {decode}");
    }
}
