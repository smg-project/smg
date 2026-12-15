use super::*;

/// Each key draws from its own sequence derived from the request seed.
#[test]
fn the_items_of_one_request_spread_over_a_tie_of_encoders() {
    let mut bed = Bed::new();
    bed.encoders = (0..8).map(|at| row(at, Role::Encode, 0, 0)).collect();
    bed.facts = vec![pushing(1); 8];
    bed.keys = (0..6).map(|item| Identity::hashed(100 + item)).collect();
    let (_, encoders, one) = bed.placed();
    assert!(!one);
    assert_eq!(encoders.len(), 6);
    let first = encoders[0];
    assert!(
        encoders.iter().any(|&encoder| encoder != first),
        "six keys over a tie of eight follow one draw: {encoders:?}"
    );
}

/// A request's ring position belongs to its routing value. Item placement must ignore it.
#[test]
fn an_item_keeps_its_encoder_wherever_its_request_stands_on_a_lent_ring() {
    let document = PolicySpec::epd_presets("consistent_hashing", "power_of_two", "power_of_two");
    let engine = document.expect("the presets").validate();
    let engine = engine.expect("the form validates");
    let mut bed = Bed::new();
    bed.encoders = (0..4).map(|at| row(at, Role::Encode, 0, 0)).collect();
    bed.facts = vec![pushing(1); 4];
    let spread = |item: u64| Identity::hashed((item + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    bed.keys = (0..6).map(spread).collect();
    let (facts, pool) = bed.asked();
    let encoders = |facts: &RequestFacts<'_>| -> Vec<u32> {
        let (_, placed) = bed.decide_asked(&engine, facts, &pool);
        placed.encoders().iter().map(|t| t.position).collect()
    };
    let own = encoders(&facts);
    assert_eq!(own.len(), 6);
    let first = own[0];
    assert!(
        own.iter().any(|&encoder| encoder != first),
        "six keys far apart on one encoder of four: {own:?}"
    );
    // Using the request's position here would send every key to that position modulo four.
    let ring = InOrder(vec!["grpc://prefill-0:9000".to_owned()]);
    for place in 0..4 {
        let places = [place];
        let lent = RequestFacts {
            ring: Some(&ring),
            ring_positions: &places,
            ..facts
        };
        assert_eq!(encoders(&lent), own, "the request stands at {place}");
    }
}

fn encoder_at(at: u32) -> String {
    format!("grpc://encoder-{at}:9000")
}

/// The gateway's lent ring identifies workers by address, so row IDs must match.
pub(super) fn addressed(count: u32) -> Vec<Candidate> {
    (0..count)
        .map(|at| Candidate {
            id: WorkerId::from_address(&encoder_at(at)),
            ..row(at, Role::Encode, 0, 0)
        })
        .collect()
}

pub(super) fn reaches(places: &[u32]) -> InOrder {
    InOrder(places.iter().map(|&at| encoder_at(at)).collect())
}

/// These stand in for hex content hashes. The low bits of their fingerprints depend only
/// on the low bits of each byte, giving eight distinct positions modulo eight.
pub(super) const TEXTS: [&str; 8] = ["a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7"];

pub(super) fn encoding_by(encode: &str) -> Engine {
    let document = PolicySpec::epd_presets(encode, "power_of_two", "power_of_two");
    let engine = document.expect("the presets").validate();
    engine.expect("the form validates")
}

pub(super) fn encoders_of(bed: &Bed, engine: &Engine) -> Vec<u32> {
    let (decision, placed) = bed.decide_with(engine);
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    placed.encoders().iter().map(|t| t.position).collect()
}

/// For per-item placement the classic gateway passes the item's hex content hash as a routing key.
#[test]
fn an_item_goes_where_the_ring_lent_for_the_items_reaches_from_its_own_text() {
    let engine = encoding_by("consistent_hashing");
    let mut bed = Bed::new();
    bed.encoders = addressed(6);
    bed.facts = vec![pushing(1); 6];
    let texts = TEXTS;
    bed.keys = texts.map(Identity::plain).to_vec();
    let own = encoders_of(&bed, &engine);
    let order = [4, 1, 5, 0, 3, 2];
    let ring = reaches(&order);
    let reached = |text: &str, offered: &[u32]| {
        let from = (ring.position(text) % 6) as usize;
        let mut walk = (0..6).map(|step| order[(from + step) % 6]);
        walk.find(|at| offered.contains(at))
            .expect("an encoder offered")
    };
    let walked = |offered: &[u32]| -> Vec<u32> {
        let of_text = |text: &&str| reached(text, offered);
        texts.iter().map(of_text).collect()
    };
    bed.ring = Some(Box::new(reaches(&order)));
    let lent = encoders_of(&bed, &engine);
    assert_eq!(lent, walked(&[0, 1, 2, 3, 4, 5]));
    assert_ne!(lent, own, "the two rings agree on every key");
    // The walk must skip both the unready owner and its successor from another class.
    let at = order.iter().position(|&at| at == lent[0]);
    let at = at.expect("an encoder of the ring");
    let (down, other) = (order[at], order[(at + 1) % 6]);
    bed.encoders[down as usize] = unready(bed.encoders[down as usize]);
    bed.facts[other as usize] = pushing(2);
    let offered: Vec<u32> = (0..6).filter(|at| ![down, other].contains(at)).collect();
    let past = encoders_of(&bed, &engine);
    assert_eq!(past, walked(&offered));
    assert_eq!(past[0], order[(at + 2) % 6], "the first key passes both");
    // Without text the same hashes stay on the stage's own ring.
    let mut bare = Bed::new();
    bare.encoders = addressed(6);
    bare.facts = vec![pushing(1); 6];
    bare.keys = texts
        .map(|text| Identity::hashed(Identity::plain(text).hash))
        .to_vec();
    bare.ring = Some(Box::new(reaches(&order)));
    assert_eq!(encoders_of(&bare, &engine), own);
}

/// If the plain ring misses, index the offered list by position modulo length, as the gateway does.
#[test]
fn a_ring_that_reaches_no_offered_encoder_places_an_item_by_its_texts_place_over_them() {
    let engine = encoding_by("consistent_hashing");
    let mut bed = Bed::new();
    bed.encoders = addressed(5);
    bed.facts = vec![pushing(1); 5];
    bed.encoders[1] = unready(bed.encoders[1]);
    let offered = [0u32, 2, 3, 4];
    let texts = TEXTS;
    bed.keys = texts.map(Identity::plain).to_vec();
    let elsewhere = || InOrder(vec!["grpc://prefill-0:9000".to_owned()]);
    let at = |text: &&str| offered[(elsewhere().position(text) % 4) as usize];
    let by_place: Vec<u32> = texts.iter().map(at).collect();
    assert!(
        offered.iter().all(|encoder| by_place.contains(encoder)),
        "the texts leave an offered encoder out: {by_place:?}"
    );
    bed.ring = Some(Box::new(elsewhere()));
    assert_eq!(encoders_of(&bed, &engine), by_place);
    // A ring that holds no worker answers a key's place too.
    bed.ring = Some(Box::new(InOrder(Vec::new())));
    assert_eq!(encoders_of(&bed, &engine), by_place);
}

/// For push without image fan-out, the gateway uses one hex digest over all items.
#[test]
fn the_one_key_goes_where_the_lent_ring_reaches_from_its_own_text() {
    let engine = encoding_by("consistent_hashing");
    let mut bed = Bed::new();
    bed.encoders = addressed(6);
    bed.facts = vec![pushing(1); 6];
    bed.keys = TEXTS.map(Identity::plain).to_vec();
    let order = [2, 5, 0, 4, 1, 3];
    let ring = reaches(&order);
    let mut homes = Vec::new();
    for digest in ["d0", "d1", "d2", "d3", "d4", "d5"] {
        bed.one = Some(Identity::plain(digest));
        bed.ring = Some(Box::new(reaches(&order)));
        let (decision, placed) = bed.decide_with(&engine);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        assert!(placed.one(), "{digest}");
        let encoders: Vec<u32> = placed.encoders().iter().map(|t| t.position).collect();
        let home = order[(ring.position(digest) % 6) as usize];
        assert_eq!(encoders, [home], "{digest}");
        homes.push(home);
    }
    assert!(
        homes.iter().any(|&home| home != homes[0]),
        "six digests at one encoder of six: {homes:?}"
    );
}

/// With the trait's default head lookup, prefix placement falls back to the stage's own ring.
#[derive(Debug)]
struct PlacesNoHead(InOrder);

impl LentRing for PlacesNoHead {
    fn position(&self, key: &str) -> u64 {
        self.0.position(key)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.0.walk(position, take);
    }
}

/// The gateway's prefix policy looks up an explicit routing key as a head, as it does for a prompt.
#[test]
fn under_the_prefix_form_an_item_goes_where_its_text_stands_as_a_head() {
    let engine = encoding_by("prefix_hash");
    let mut bed = Bed::new();
    bed.encoders = addressed(6);
    bed.facts = vec![pushing(1); 6];
    let texts = TEXTS;
    bed.keys = texts.map(Identity::plain).to_vec();
    let own = encoders_of(&bed, &engine);
    let order = [3, 0, 4, 2, 5, 1];
    let ring = reaches(&order);
    let by = |place: u64| order[(place % 6) as usize];
    let as_head = |text: &&str| {
        by(ring
            .head_position(Head::Text(text))
            .expect("a head's place"))
    };
    let as_heads: Vec<u32> = texts.iter().map(as_head).collect();
    let as_keys: Vec<u32> = texts.iter().map(|text| by(ring.position(text))).collect();
    assert_ne!(as_heads, as_keys, "the two questions answer alike");
    bed.ring = Some(Box::new(reaches(&order)));
    assert_eq!(encoders_of(&bed, &engine), as_heads);
    bed.ring = Some(Box::new(PlacesNoHead(reaches(&order))));
    assert_eq!(encoders_of(&bed, &engine), own);
}

/// Counts in order of key positions, head positions and walks.
#[derive(Debug)]
struct Counted(InOrder, Arc<[AtomicU32; 3]>);

impl LentRing for Counted {
    fn position(&self, key: &str) -> u64 {
        self.1[0].fetch_add(1, Ordering::Relaxed);
        self.0.position(key)
    }

    fn head_position(&self, head: Head<'_>) -> Option<u64> {
        self.1[1].fetch_add(1, Ordering::Relaxed);
        self.0.head_position(head)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        self.1[2].fetch_add(1, Ordering::Relaxed);
        self.0.walk(position, take);
    }
}

/// The gateway can share a model ring across item picks. Only keys with text ask the lender here.
#[test]
fn the_lent_ring_is_asked_once_a_key_and_only_under_a_profile_that_reads_one() {
    let order = [1, 3, 0, 2];
    let asked = |encode: &str, keys: &[Identity<'static>]| {
        let counts: Arc<[AtomicU32; 3]> = Arc::default();
        let mut bed = Bed::new();
        bed.encoders = addressed(4);
        bed.facts = vec![pushing(1); 4];
        bed.keys = keys.to_vec();
        bed.ring = Some(Box::new(Counted(reaches(&order), Arc::clone(&counts))));
        let (decision, _) = bed.decide_with(&encoding_by(encode));
        assert!(
            matches!(decision, Decision::Pick(_)),
            "{encode}: {decision:?}"
        );
        [0, 1, 2].map(|at| counts[at].load(Ordering::Relaxed))
    };
    let mut keys = TEXTS.map(Identity::plain).to_vec();
    keys.push(Identity::hashed(77));
    assert_eq!(asked("consistent_hashing", &keys), [8, 0, 8]);
    assert_eq!(asked("prefix_hash", &keys), [0, 8, 8]);
    assert_eq!(asked("power_of_two", &keys), [0, 0, 0]);
    assert_eq!(asked("consistent_hashing", &[]), [0, 0, 0]);
}

/// Key fingerprint, run seed, presence of a lent ring and number of stated positions.
type KeyNote = (u64, u64, bool, usize);

/// Making this filter soft keeps the opening pass out of the per-key notes.
#[derive(Debug)]
struct NotesItsKeys(Arc<parking_lot::Mutex<Vec<KeyNote>>>);

impl framework::Filter for NotesItsKeys {
    fn name(&self) -> &'static str {
        "notes-its-keys"
    }

    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        let note = (
            facts.session_key.hash,
            facts.seed,
            facts.ring.is_some(),
            facts.ring_positions.len(),
        );
        let mut notes = self.0.lock();
        if notes.last() != Some(&note) {
            notes.push(note);
        }
        true
    }

    fn soft(&self) -> bool {
        true
    }
}

/// A textless key between two placed keys must inherit neither ring nor position.
#[test]
fn a_key_states_its_own_key_seed_and_place_whatever_the_key_before_stated() {
    let mut engine = encoding_by("consistent_hashing");
    let mut bed = Bed::new();
    bed.encoders = addressed(4);
    bed.facts = vec![pushing(1); 4];
    let keys = [
        Identity::plain(TEXTS[0]),
        Identity::hashed(77),
        Identity::plain(TEXTS[1]),
    ];
    bed.keys = keys.to_vec();
    bed.ring = Some(Box::new(reaches(&[1, 3, 0, 2])));
    let (facts, _) = bed.asked();
    let plan = engine
        .prefill_entry_of(&facts)
        .map(|entry| entry.binding.plan);
    let Some(Plan::Epd { encode }) = plan else {
        panic!("the epd plan, not {plan:?}");
    };
    let at = usize::from(encode);
    let notes = Arc::<parking_lot::Mutex<Vec<KeyNote>>>::default();
    let filter = NotesItsKeys(Arc::clone(&notes));
    own(&mut engine.profiles[at]).filters.push(Box::new(filter));
    engine.marks[at] = framework::Marks::of(&engine.profiles[at], engine.orders[at]);
    refold(&mut engine);
    let (decision, placed) = bed.decide_with(&engine);
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(placed.encoders().len(), keys.len());
    let mut seeds = Draw::new(Draw::new(facts.seed).next_u64());
    let stated: Vec<KeyNote> = keys
        .iter()
        .map(|key| {
            let text = key.plain.is_some();
            (key.hash, seeds.next_u64(), text, usize::from(text))
        })
        .collect();
    assert_eq!(*notes.lock(), stated);
}
