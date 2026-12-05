//! The cases of a frame that states its request's place on its gateway's
//! ring (`RequestFacts.ring_positions`), and of an encode request whose
//! keys carry their text. The workers are the wire contract's three and
//! the places the ones it records of a gateway's own ring. So a decision
//! that a place decides names the worker that ring gives the value.

use super::{
    encode::{encoders_of, served_encode},
    *,
};
use crate::{
    policies::consistent_hashing::LentRing,
    service::controller::decision_slots::tests::encode::{member_of, ENCODED, PUSHING},
};

/// The preset whose profile is the plain hash ring: the one whose word
/// for a request is its routing value's own place.
const RING: &str = "consistent_hashing";

/// Three values of the contract: where each stands, then the place among
/// the workers `w0`, `w1` and `w2` of its owner, and of the worker that
/// takes it where the owner is gone. They are "session-a",
/// "conversation-7" and "routing-key".
const KNOWN: [(u64, usize, usize); 3] = [
    (0xf73b_ad05_1bc2_1359, 2, 1),
    (0xdda2_2bac_6f8c_d08f, 0, 1),
    (0x96f9_2799_c8b2_8a93, 1, 0),
];

/// `frame` under the one key every case's request bears, with `place`
/// stated as where that request stands on its gateway's ring.
fn placed(frame: proto::DecideRequest, place: Option<u64>) -> proto::DecideRequest {
    let mut frame = keyed(frame, 17);
    let facts = frame.facts.as_mut().expect("the case's frame has facts");
    facts.ring_positions = place.into_iter().collect();
    frame
}

/// A store under the preset `name` as generation 1, over the contract's
/// three workers in the single role and one worker of each other role:
/// the store, the holder of its worker objects and the three.
fn ringed(name: &str) -> (Arc<MemoryStore>, Arc<Objects<Members>>, Vec<WorkerId>) {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    let (singles, _) = fleet(&store, &objects);
    store
        .apply(preset(name, 1))
        .expect("above the unbound start");
    (store, objects, singles)
}

/// The worker the `n`th single request's frame is sent to, with `place`
/// stated as its request's.
fn sent_to(
    store: &MemoryStore,
    objects: &Objects<Members>,
    n: u8,
    place: Option<u64>,
) -> Option<WorkerId> {
    let now = Instant::now();
    let frame = placed(frame_for(MODEL, n, u64::from(n)), place);
    first(&served(store, objects, frame, GATEWAY, (now, now), None))
}

/// The addresses the replica's ring over `model`'s workers asks about on
/// its walk from `place`, in its order.
fn walked(objects: &Objects<Members>, model: &str, place: u64) -> Vec<String> {
    let generation = objects.registry().model_generation(model);
    let generation = generation.expect("the model's generation");
    let mut asked = Vec::new();
    objects.ring(&generation).walk(place, &mut |address| {
        asked.push(address.to_owned());
        false
    });
    asked
}

/// Each decode of a pair's case beside its address.
type Decodes = [(String, WorkerId); 3];

/// What [`ringed_pair`] lays: the store, the holder of its worker
/// objects, the prefills, and the decodes.
type RingedPair = (
    Arc<MemoryStore>,
    Arc<Objects<Members>>,
    [WorkerId; 3],
    Decodes,
);

/// A store under a pair of two plain rings, with the contract's three
/// workers as its prefills and three decodes beside them.
fn ringed_pair() -> RingedPair {
    let mut document = PolicySpec::pair_presets(RING, RING).expect("presets of this build");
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

/// The decode the replica's ring gives `place`: the first decode its walk
/// from there asks about.
fn decode_at(objects: &Objects<Members>, decodes: &Decodes, place: u64) -> WorkerId {
    let walk = walked(objects, PAIRED, place);
    let reached = walk.iter().find_map(|address| {
        let decode = decodes.iter().find(|(url, _)| url == address);
        decode.map(|(_, id)| *id)
    });
    reached.expect("a decode stands on the ring")
}

/// A frame that states its request's place is sent to the worker its
/// gateway's own ring gives that place: the three values the contract
/// records go to their three owners, under one key. A frame that states
/// no place is placed by the replica's own ring, by its key: one worker,
/// whatever its seed.
#[test]
fn a_frames_place_takes_the_worker_its_gateways_ring_gives_it() {
    let (store, objects, singles) = ringed(RING);
    for (n, (place, owner, _)) in (1..).zip(KNOWN) {
        let sent = sent_to(&store, &objects, n, Some(place));
        assert_eq!(sent, Some(singles[owner]), "the place {place:#x}");
    }
    let own = sent_to(&store, &objects, 7, None);
    assert!(own.is_some_and(|own| singles.contains(&own)));
    assert_eq!(
        sent_to(&store, &objects, 8, None),
        own,
        "one key, one worker"
    );
}

/// Keyed frames that state no place spread over the replica's own ring:
/// each key keeps one worker at every seed, and 32 keys take more than one
/// of the three.
#[test]
fn keyed_frames_that_state_no_place_spread_over_the_replicas_own_ring() {
    let (store, objects, singles) = ringed(RING);
    let now = Instant::now();
    // Which of the three the frame of `key` is sent to, at `seed`.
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

/// The ring is its generation's. Where a place's owner leaves, the next
/// generation's ring gives the place the next worker of its walk, as a
/// gateway's own ring does with the owner gone.
#[test]
fn a_place_whose_owner_left_takes_the_next_worker_of_its_walk() {
    let (store, objects, singles) = ringed(RING);
    let (place, owner, next) = KNOWN[0];
    assert_eq!(
        sent_to(&store, &objects, 1, Some(place)),
        Some(singles[owner])
    );
    let row = objects.read_row(singles[owner]).expect("the owner's row");
    let removed = objects.remove(&store, singles[owner], row.revision);
    assert!(removed.is_some(), "the owner's row leaves");
    assert_eq!(
        sent_to(&store, &objects, 2, Some(place)),
        Some(singles[next])
    );
}

/// Under a document whose ring places a request by another word the
/// frame's place is not read, and the replica lends no ring: the
/// contract's recipe is a routing value's alone. Each frame goes where
/// the same frame with no place goes, under the prefix form and under a
/// profile that reads no ring.
#[test]
fn a_frames_place_is_not_read_under_another_word_of_the_document() {
    let (store, objects, _) = ringed("prefix_hash");
    let bare = sent_to(&store, &objects, 1, None);
    assert!(bare.is_some(), "the key's own worker");
    for (n, (place, ..)) in (2..).zip(KNOWN) {
        assert_eq!(sent_to(&store, &objects, n, Some(place)), bare);
    }

    let (store, objects, _) = ringed("round_robin");
    let turns = |place| {
        let sent = (1..=6).map(|n| sent_to(&store, &objects, n, place));
        sent.collect::<Vec<_>>()
    };
    let (first, again) = (turns(None), turns(Some(KNOWN[0].0)));
    // The turns go on over the three workers, whatever a frame states.
    let distinct = |turns: &[Option<WorkerId>]| turns.iter().collect::<BTreeSet<_>>().len();
    assert_eq!((distinct(&first), distinct(&again)), (3, 3));
}

/// A pair's frame states one place for its two sides. Under a pair of two
/// plain rings each side takes the first worker of its own list that the
/// walk from the place reaches: the prefill the contract records, and the
/// decode the replica's ring names first among the decodes.
#[test]
fn a_pairs_frame_places_both_its_sides_by_its_one_place() {
    let (store, objects, prefills, decodes) = ringed_pair();
    let now = Instant::now();
    for (n, (place, owner, _)) in (1..).zip(KNOWN) {
        let frame = placed(at_prefill(n, WireModes::NONE, None), Some(place));
        let answer = served_pair(&store, &objects, frame, GATEWAY, now);
        let pair = (prefills[owner], decode_at(&objects, &decodes, place));
        let named = pairs_of(&answer).first().copied();
        assert_eq!(named, Some(pair), "the place {place:#x}");
    }
}

/// A decode call's frame states its pair's place again, and the decode
/// decided again takes the decode the walk from that place reaches: the
/// one its pair's first decision named.
#[test]
fn a_decode_calls_frame_places_its_decode_by_its_pairs_place() {
    let (store, objects, prefills, decodes) = ringed_pair();
    let now = Instant::now();
    let unread = Arc::new(LoadSnapshot::default());
    for (n, (place, owner, _)) in (1..).zip(KNOWN) {
        let frame = placed(at_call(n, LeaseId(1), WireModes::NONE, None), Some(place));
        let (asked, given) = ((GATEWAY, now), (&unread, None));
        let held = (prefills[owner], None);
        let answer = served_call(&store, &objects, frame, asked, held, given);
        let decode = decode_at(&objects, &decodes, place);
        let named = pairs_of(&answer).first().map(|pair| pair.1);
        assert_eq!(named, Some(decode), "the place {place:#x}");
    }
}

/// An encode request's key that carries its text takes the encoder the
/// ring gives that text, under an encode profile that is the plain ring:
/// the two texts the contract records as the hex of a content hash go to
/// their owners, in the keys' order, whatever the request's seed. A key
/// stated as a hash states no place, and the encode stage's own ring
/// places it: one encoder for the one hash.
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
          "profiles": { "encode": "encoders", "prefill": "prefills", "decode": "decodes" } }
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
    // The `n`th encode request's frame with `keys` as its items' keys.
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
