//! For plain and prefix hashing, the replica walks its model generation's ring from the
//! gateway's `RequestFacts.ring_positions`. Plain hashing uses a routing value's position.
//! Prefix hashing takes head positions deepest first. With no position, both presets here
//! use the key regardless of seed.

use super::{
    encode::{encoders_of, served_encode},
    *,
};
use crate::{
    document::spec::{Bounds, Override},
    policies::consistent_hashing::LentRing,
    service::controller::{
        decision_slots::tests::encode::{member_of, ENCODED, PUSHING},
        Controller,
    },
};

const RING: &str = "consistent_hashing";

const HEADS: &str = "prefix_hash";

const WORDS: [&str; 2] = [RING, HEADS];

const TURNS: &str = "round_robin";

/// Gateway ring positions for `session-a`, `conversation-7` and `routing-key`, in order.
/// Each tuple gives the position, owner index in w0–w2 and successor index if the owner leaves.
const KNOWN: [(u64, usize, usize); 3] = [
    (0xf73b_ad05_1bc2_1359, 2, 1),
    (0xdda2_2bac_6f8c_d08f, 0, 1),
    (0x96f9_2799_c8b2_8a93, 1, 0),
];

fn placed(frame: proto::DecideRequest, place: Option<u64>) -> proto::DecideRequest {
    stated(frame, place.as_slice())
}

/// Keep the key fixed to isolate the effect of the gateway's positions.
fn stated(frame: proto::DecideRequest, places: &[u64]) -> proto::DecideRequest {
    let mut frame = keyed(frame, 17);
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.ring_positions = places.to_vec();
    frame
}

/// `fleet` includes one worker of each other role. The returned IDs follow `w0`, `w1`, `w2`.
fn ringed(name: &str) -> (Arc<MemoryStore>, Arc<Objects<Members>>, Vec<WorkerId>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    store
        .apply(preset(name, 1))
        .expect("above the unbound start");
    (store, objects, singles)
}

fn sent_to(
    store: &MemoryStore,
    objects: &Objects<Members>,
    n: u8,
    place: Option<u64>,
) -> Option<WorkerId> {
    sent_by(store, objects, n, place.as_slice())
}

fn sent_by(
    store: &MemoryStore,
    objects: &Objects<Members>,
    n: u8,
    places: &[u64],
) -> Option<WorkerId> {
    let now = Instant::now();
    let frame = stated(frame_for(MODEL, n, u64::from(n)), places);
    first(&served(store, objects, frame, GATEWAY, (now, now), None))
}

fn walked(objects: &Objects<Members>, model: &str, place: u64) -> Vec<String> {
    let generation = objects.registry().model_generation(model);
    let generation = generation.expect("the model's generation");
    let mut asked = Vec::new();
    let ring = objects.ring(&generation, model);
    ring.walk(place, &mut |address| {
        asked.push(address.to_owned());
        false
    });
    asked
}

type Decodes = [(String, WorkerId); 3];

/// The last two fields list prefills by index and decodes by address and ID.
type RingedPair = (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    [WorkerId; 3],
    Decodes,
);

/// The contract's three workers serve as prefills here.
fn ringed_pair(name: &str) -> RingedPair {
    let mut document = PolicySpec::pair_presets(name, name).expect("presets of this build");
    document.generation = 1;
    let store = Arc::new(MemoryStore::new());
    store
        .apply(staged(&document, &StageRegistry::builtin()))
        .expect("above the unbound start");
    MemoryStore::set_term(&store, 1);
    let objects = holder(&store);
    let member = |name: &str, role| side_member(&store, &objects, name, role, None);
    let prefills = ["w0", "w1", "w2"].map(|name| member(name, Role::Prefill));
    let decodes = ["d0", "d1", "d2"].map(|name| {
        let id = member(name, Role::Decode);
        (format!("http://{name}:8000"), id)
    });
    (store, objects, prefills, decodes)
}

fn decode_at(objects: &Objects<Members>, decodes: &Decodes, place: u64) -> WorkerId {
    let walk = walked(objects, PAIRED, place);
    let reached = walk.iter().find_map(|address| {
        let decode = decodes.iter().find(|(url, _)| url == address);
        decode.map(|(_, id)| *id)
    });
    reached.expect("a decode stands on the ring")
}

#[test]
fn a_frames_place_takes_the_worker_its_gateways_ring_gives_it() {
    for word in WORDS {
        let (store, objects, singles) = ringed(word);
        for (n, (place, owner, _)) in (1..).zip(KNOWN) {
            let sent = sent_to(&store, &objects, n, Some(place));
            assert_eq!(sent, Some(singles[owner]), "{word}: the place {place:#x}");
        }
        let own = sent_to(&store, &objects, 7, None);
        assert!(own.is_some_and(|own| singles.contains(&own)), "{word}");
        let again = sent_to(&store, &objects, 8, None);
        assert_eq!(again, own, "{word}: one key, one worker");
    }
}

/// Shallower heads are for bounded load. Here the deepest head's owner is within the bound.
#[test]
fn a_frames_heads_take_the_worker_its_gateways_ring_gives_the_deepest() {
    let (store, objects, singles) = ringed(HEADS);
    for (n, (place, owner, _)) in (1..).zip(KNOWN) {
        let behind = KNOWN.iter().map(|known| known.0);
        let behind = behind.filter(|&other| other != place);
        let places: Vec<u64> = [place].into_iter().chain(behind).collect();
        let sent = sent_by(&store, &objects, n, &places);
        assert_eq!(sent, Some(singles[owner]), "the place {place:#x}");
    }
}

#[test]
fn keyed_frames_that_state_no_place_spread_over_the_replicas_own_ring() {
    let (store, objects, singles) = ringed(RING);
    let now = Instant::now();
    let sent = |key, seed: u64| {
        let frame = keyed(frame_for(MODEL, 1, seed), key);
        let named = first(&served(&store, &objects, frame, GATEWAY, (now, now), None));
        let named = named.expect("a pick over a free pool");
        let place = singles.iter().position(|&single| single == named);
        place.expect("a worker of the three")
    };
    let mut owners = BTreeSet::new();
    for key in 1..=32 {
        let owner = sent(key, 1);
        for seed in [2, 3] {
            assert_eq!(sent(key, seed), owner, "key {key} at seed {seed}");
        }
        owners.insert(owner);
    }
    assert!(owners.len() > 1, "32 keys on one of three: {owners:?}");
}

/// The next generation must agree with the gateway's walk after removal for both ring forms.
#[test]
fn a_place_whose_owner_left_takes_the_next_worker_of_its_walk() {
    for word in WORDS {
        let (store, objects, singles) = ringed(word);
        let (place, owner, next) = KNOWN[0];
        let sent = sent_to(&store, &objects, 1, Some(place));
        assert_eq!(sent, Some(singles[owner]), "{word}");
        let row = objects.read_row(singles[owner]).expect("the owner's row");
        let removed = objects.remove(&store, singles[owner], row.revision);
        assert!(removed.is_some(), "the owner's row leaves");
        let sent = sent_to(&store, &objects, 2, Some(place));
        assert_eq!(sent, Some(singles[next]), "{word}");
    }
}

/// The binding with default profile `own` allows overrides. So does the optional `long`
/// binding, which comes first but requires at least 1,024 tokens, more than any frame here.
fn ringed_naming(
    own: &str,
    long: Option<&str>,
) -> (Arc<MemoryStore>, Arc<Objects<Members>>, Vec<WorkerId>) {
    let mut document = PolicySpec::preset(HEADS).expect("a preset of this build");
    document.generation = 1;
    for other in [RING, TURNS] {
        let other = PolicySpec::preset(other).expect("a preset of this build");
        document.profiles.extend(other.profiles);
    }
    let binding = &mut document.bindings[0];
    binding.profile = Some(own.into());
    binding.profile_override = Override::Allowed;
    if let Some(long) = long {
        let mut first = document.bindings[0].clone();
        first.profile = Some(long.into());
        first.matcher.prompt_tokens = Some(Bounds {
            min: Some(1_024),
            max: None,
        });
        document.bindings.insert(0, first);
    }
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    store
        .apply(staged(&document, &catalog))
        .expect("above the unbound start");
    (store, objects, singles)
}

/// A plain-ring binding treats a supplied position as a routing value's. A named prefix profile
/// must then fall back to the key. For prefix or round robin, the named profile sets the rule.
#[test]
fn a_frame_that_names_its_profile_is_lent_the_ring_by_the_deciding_documents_word() {
    for own in [RING, HEADS, TURNS] {
        let (store, objects, singles) = ringed_naming(own, None);
        let now = Instant::now();
        let mut asked = 0_u8;
        let mut sent = |place: Option<u64>, name: &str| {
            asked += 1;
            let frame = frame_for(MODEL, asked, u64::from(asked));
            let mut frame = placed(frame, place);
            frame.named_profile = name.as_bytes().to_vec();
            first(&served(&store, &objects, frame, GATEWAY, (now, now), None))
        };
        let by_key = sent(None, HEADS);
        assert!(by_key.is_some(), "{own}: the replica's own ring places");
        for (place, owner, _) in KNOWN {
            let owner = Some(singles[owner]);
            assert_eq!(sent(Some(place), RING), owner, "{own}: {place:#x}");
            let by_heads = if own == RING { by_key } else { owner };
            assert_eq!(sent(Some(place), HEADS), by_heads, "{own}: {place:#x}");
            if own != TURNS {
                assert_eq!(sent(Some(place), ""), owner, "{own}: {place:#x}");
            }
        }
    }
}

/// Using the model's first profile would reverse both results for these short prompts.
#[test]
fn a_named_frame_is_lent_the_ring_by_its_own_bindings_word_under_two_ring_rules() {
    for (long, short) in [(RING, HEADS), (HEADS, RING)] {
        let (store, objects, singles) = ringed_naming(short, Some(long));
        let now = Instant::now();
        let mut asked = 0_u8;
        let mut sent = |place: Option<u64>| {
            asked += 1;
            let frame = frame_for(MODEL, asked, u64::from(asked));
            let mut frame = placed(frame, place);
            frame.named_profile = HEADS.as_bytes().to_vec();
            first(&served(&store, &objects, frame, GATEWAY, (now, now), None))
        };
        let by_key = sent(None);
        assert!(by_key.is_some(), "{short}: the replica's own ring places");
        for (place, owner, _) in KNOWN {
            let lent = if short == RING {
                by_key
            } else {
                Some(singles[owner])
            };
            assert_eq!(sent(Some(place)), lent, "{short}: {place:#x}");
        }
    }
}

/// Round robin borrows no ring, so stating a position must leave the rotation unchanged.
#[test]
fn a_frames_place_is_not_read_under_a_profile_that_reads_no_ring() {
    let (store, objects, _) = ringed("round_robin");
    let turns = |place| {
        let sent = (1..=6).map(|n| sent_to(&store, &objects, n, place));
        sent.collect::<Vec<_>>()
    };
    let (first, again) = (turns(None), turns(Some(KNOWN[0].0)));
    let distinct = |turns: &[Option<WorkerId>]| turns.iter().collect::<BTreeSet<_>>().len();
    assert_eq!((distinct(&first), distinct(&again)), (3, 3));
}

/// Each side takes the first worker of its role on the same walk under either ring form.
#[test]
fn a_pairs_frame_places_both_its_sides_by_its_one_place() {
    for word in WORDS {
        let (store, objects, prefills, decodes) = ringed_pair(word);
        let now = Instant::now();
        for (n, (place, owner, _)) in (1..).zip(KNOWN) {
            let frame = placed(at_prefill(n, WireModes::NONE, None), Some(place));
            let answer = served_pair(&store, &objects, frame, GATEWAY, now);
            let pair = (prefills[owner], decode_at(&objects, &decodes, place));
            let named = pairs_of(&answer).first().copied();
            assert_eq!(named, Some(pair), "{word}: the place {place:#x}");
        }
    }
}

/// Repeating the position must give the same decode as the pair's first decision.
#[test]
fn a_decode_calls_frame_places_its_decode_by_its_pairs_place() {
    for word in WORDS {
        let (store, objects, prefills, decodes) = ringed_pair(word);
        let now = Instant::now();
        let unread = Arc::new(LoadSnapshot::default());
        for (n, (place, owner, _)) in (1..).zip(KNOWN) {
            let frame = placed(at_call(n, LeaseId(1), WireModes::NONE, None), Some(place));
            let (asked, given) = ((GATEWAY, now), (&unread, None));
            let held = (prefills[owner], None);
            let answer = served_call(&store, &objects, frame, asked, held, given);
            let decode = decode_at(&objects, &decodes, place);
            let named = pairs_of(&answer).first().map(|pair| pair.1);
            assert_eq!(named, Some(decode), "{word}: the place {place:#x}");
        }
    }
}

/// Hex text maps to the contract's encoders regardless of seed. A hash alone gives no position,
/// so the encode stage uses its own ring. No side of this binding reads the worker number.
#[test]
fn an_items_key_that_carries_its_text_takes_the_encoder_the_ring_gives_it() {
    let document = r#"{
      "apiVersion": "smg.policy/v1",
      "generation": 1,
      "profiles": {
        "encoders": { "filter": ["healthy"], "score": ["consistent-hash"], "pick": "best" },
        "prefills": { "filter": ["healthy"], "pick": "random" },
        "decodes": { "filter": ["healthy"], "pick": "random" }
      },
      "bindings": [
        { "plan": "epd",
          "profile": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" } }
      ]
    }"#;
    let document: PolicySpec = serde_json::from_str(document).expect("a document of this build");
    let store = Arc::new(MemoryStore::new());
    store
        .apply(staged(&document, &StageRegistry::builtin()))
        .expect("above the unbound start");
    let objects = holder(&store);
    let member = |name: &str, role| member_of(&store, &objects, ENCODED, name, role, PUSHING);
    let encoders = ["w0", "w1", "w2"].map(|name| member(name, Role::Encode));
    member("p0", Role::Prefill);
    member("d0", Role::Decode);
    let now = Instant::now();
    let asking = |n: u8, keys: Vec<proto::identity::Form>| {
        let mut frame = frame_for(ENCODED, n, u64::from(n));
        let facts = frame.facts.as_mut().expect("the case's frame has facts");
        facts.phase = proto::Phase::Encode.into();
        let keys = keys
            .into_iter()
            .map(|form| proto::Identity { form: Some(form) });
        frame.encode = Some(proto::EncodeItems {
            keys: keys.collect(),
            ..proto::EncodeItems::default()
        });
        frame.named_worker = n.is_multiple_of(2).then_some(0);
        let (_, placed) = served_encode(&store, &objects, frame, GATEWAY, now);
        encoders_of(placed.as_ref())
    };
    let plain = proto::identity::Form::Plain;
    let (hex, effs) = ("0123456789abcdef".repeat(4), "f".repeat(64));
    for n in 1..=8 {
        let placed = asking(n, vec![plain(hex.clone()), plain(effs.clone())]);
        assert_eq!(placed, [encoders[0], encoders[2]], "request {n}");
    }
    let hashed = |n| asking(n, vec![proto::identity::Form::Hash(99)]);
    let own = hashed(9);
    assert_eq!(own.len(), 1);
    assert_eq!(hashed(10), own, "one hash, one encoder");
}
