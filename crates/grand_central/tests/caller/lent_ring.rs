//! The program lends the model generation's ring with each request. Under `consistent_hashing`,
//! the walk starts at the first entry at or past the key's position, wrapping if needed.
//! Join order must not matter. A pair takes the first worker of each role on the same walk.
//! A second decode ask must also borrow the ring.
//!
//! The gateway lends its classic `HashRing` for phases placed by ring. Until the generation's
//! ring is filled, `ModelRing::of` uses the registry's retained ring or, if none, an empty one.

use std::{
    collections::BTreeSet,
    sync::{Arc, Mutex},
};

use http::{HeaderMap, HeaderValue};
use smg_grand_central::{
    document::{DecodePick, PolicySettings},
    engine::{Identity, WorkerId},
    policies::consistent_hashing::LentRing,
};
use smg_worker::{identity::basic::Worker, worker::WorkerType};

use crate::{
    pair::{self, typed, PLAIN},
    program::{Answer, Asked, Program},
    served, under, under_encode, under_pairs, workers, MODEL,
};

/// The header a gateway's settings read a routing key from.
const KEY_HEADER: &str = "x-smg-routing-key";

fn keys() -> Vec<String> {
    (0..16).map(|key| format!("session-{key}")).collect()
}

fn walked(program: &Program, value: &str) -> Vec<String> {
    let lists = program.published(MODEL).expect("the model's generation");
    lists.ring().walked(value).map(str::to_owned).collect()
}

fn served_under(program: &Program, key: &str) -> Answer {
    let mut headers = HeaderMap::new();
    let value = HeaderValue::from_str(key).expect("a header's value");
    headers.insert(KEY_HEADER, value);
    let asked = Asked {
        headers: Some(&headers),
        ..PLAIN
    };
    program.serve(&asked)
}

/// Even keys differing only in their suffix should spread across this ring.
#[test]
fn a_routing_key_goes_to_the_worker_the_programs_ring_puts_it_on() {
    let fleet = workers(4);
    let (program, _loads, _task) = under(PolicySettings::ConsistentHashing, &fleet, served);
    let mut owners = BTreeSet::new();
    for key in keys() {
        let owner = walked(&program, &key).swap_remove(0);
        for _ in 0..2 {
            let answer = served_under(&program, &key);
            assert_eq!((answer.status, &answer.sent), (200, &vec![owner.clone()]));
        }
        owners.insert(owner);
    }
    assert_eq!(owners.len(), fleet.len(), "the keys reach every worker");
}

#[test]
fn a_ring_is_in_the_order_of_its_workers_places() {
    let fleet = workers(4);
    let (program, _loads, _task) = under(PolicySettings::ConsistentHashing, &fleet, served);
    for worker in &fleet {
        let walk = walked(&program, worker.url());
        assert_eq!(walk[0], worker.url(), "the walk from its own address");
    }
    let mut backwards = workers(4);
    backwards.reverse();
    let (other, _loads, _task) = under(PolicySettings::ConsistentHashing, &backwards, served);
    for key in keys() {
        assert_eq!(walked(&program, &key), walked(&other, &key), "{key}");
    }
}

/// Only the departing worker's keys should move, each to its successor.
#[test]
fn a_worker_that_leaves_hands_its_keys_to_the_next_on_the_ring() {
    let fleet = workers(4);
    let (program, _loads, _task) = under(PolicySettings::ConsistentHashing, &fleet, served);
    let keys = keys();
    let before: Vec<Vec<String>> = keys.iter().map(|key| walked(&program, key)).collect();
    let left = before[0][0].clone();
    assert!(program.leave(&left), "a worker that joined leaves");
    let mut moved = 0;
    for (key, walk) in keys.iter().zip(&before) {
        let expected = if walk[0] == left {
            moved += 1;
            &walk[1]
        } else {
            &walk[0]
        };
        let answer = served_under(&program, key);
        assert_eq!(
            (answer.status, &answer.sent),
            (200, &vec![expected.clone()])
        );
    }
    assert!((1..keys.len()).contains(&moved), "{moved} keys moved");
}

#[test]
fn a_retry_walks_on_from_the_worker_it_tried() {
    let fleet = workers(4);
    let failing = Arc::new(Mutex::new(String::new()));
    let fails = Arc::clone(&failing);
    let sends = move |worker: &dyn Worker| {
        let failing = fails.lock().expect("no case panicked");
        if worker.url() == *failing {
            502
        } else {
            200
        }
    };
    let (program, _loads, _task) = under(PolicySettings::ConsistentHashing, &fleet, sends);
    for key in keys() {
        let walk = walked(&program, &key);
        failing
            .lock()
            .expect("no case panicked")
            .clone_from(&walk[0]);
        let answer = served_under(&program, &key);
        assert_eq!(
            (answer.status, &answer.sent[..]),
            (200, &walk[..2]),
            "the key {key}"
        );
    }
}

/// The engine uses the ID walk alone. For a full walk, `LentRing::walk_ids` must visit
/// each worker once in the same order as the address walk.
#[test]
fn the_rings_two_walks_name_the_same_workers() {
    let fleet = workers(4);
    let (program, _loads, _task) = under(PolicySettings::ConsistentHashing, &fleet, served);
    let lists = program.published(MODEL).expect("the model's generation");
    let ring = lists.ring();
    for key in keys() {
        let position = ring.position(&key);
        let (mut by_address, mut by_id) = (Vec::new(), Vec::new());
        ring.walk(position, &mut |address| {
            by_address.push(WorkerId::from_address(address));
            false
        });
        ring.walk_ids(position, &mut |id| {
            by_id.push(id);
            false
        });
        assert_eq!(by_id.len(), fleet.len(), "each worker once: the key {key}");
        assert_eq!(by_id, by_address, "the key {key}");
    }
}

#[test]
fn a_pairs_two_sides_are_walked_on_the_one_ring() {
    let fleet = pair::fleet(3, 3);
    let (program, _loads, _task) = under_pairs(PolicySettings::ConsistentHashing, &fleet, served);
    for key in keys() {
        let walk = walked(&program, &key);
        let first = |kind: &str| {
            let of_kind = walk.iter().find(|address| address.contains(kind));
            of_kind.expect("a worker of the kind").clone()
        };
        let expected = vec![first("prefill"), first("decode")];
        let answer = served_under(&program, &key);
        assert_eq!((answer.status, &answer.sent), (200, &expected), "{key}");
    }
}

#[test]
fn a_decode_asked_again_is_walked_on_the_ring_its_second_ask_lends() {
    let fleet = pair::fleet(1, 3);
    let ring = PolicySettings::ConsistentHashing;
    let document = pair::picked(DecodePick::AfterPrefill, ring.clone(), ring);
    let (program, _loads, _task) = pair::in_turn(&document, &fleet, served);
    let mut decodes = BTreeSet::new();
    for key in keys() {
        let walk = walked(&program, &key);
        let first = walk.iter().find(|address| address.contains("decode"));
        let first = first.expect("a decode").clone();
        let expected = vec![pair::prefill(0), first.clone()];
        let answer = served_under(&program, &key);
        assert_eq!((answer.status, &answer.sent), (200, &expected), "{key}");
        decodes.insert(first);
    }
    assert!(decodes.len() > 1, "the keys spread over the decodes");
}

/// Items use the content hash as the ring key even when neither side of the pair reads a ring.
#[test]
fn an_item_goes_to_the_encoder_the_ring_reaches_from_its_text() {
    let encoders = (0..3).map(|at| {
        let address = format!("http://encode-{at}:8000");
        typed(&address, WorkerType::Encode)
    });
    let pairs = pair::fleet(1, 1);
    let fleet: Vec<Arc<dyn Worker>> = pairs.into_iter().chain(encoders).collect();
    let (program, _loads, _task) = under_encode(PolicySettings::RoundRobin, &fleet, served);
    let mut taken = BTreeSet::new();
    for content in 0..16 {
        let text = format!("content-{content}");
        let walk = walked(&program, &text);
        let encoder = walk.iter().find(|address| address.contains("encode"));
        let encoder = encoder.expect("an encoder").clone();
        let keys = [Identity::plain(&text)];
        let asked = Asked {
            items: &keys,
            ..PLAIN
        };
        let answer = program.serve(&asked);
        assert_eq!((answer.status, &answer.sent[0]), (200, &encoder), "{text}");
        taken.insert(encoder);
    }
    assert!(taken.len() > 1, "sixteen contents on one encoder");
}
