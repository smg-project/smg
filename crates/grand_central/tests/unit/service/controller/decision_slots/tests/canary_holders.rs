//! A canary profile that alone reads who holds a prompt, through a
//! controller's deciding call: a frame the canary takes is named its
//! holders from the engine's record of sent prefixes, and a frame it leaves
//! is named none.

use super::*;
use crate::Draw;

/// The share of the frames the canary takes, in a hundred.
const SHARE: u8 = 50;

/// The `least_load` preset as generation 1 with the `cache_aware` preset's
/// profile as its binding's canary, for [`SHARE`] of the seeds. The index
/// is a hash index whose view holds a boundary at every block, as
/// [`keyed_cache_aware`]'s is: a decision that is named its rows reads and
/// writes the engine's record of sent prefixes.
fn canary_holding() -> AppliedSpec {
    let mut document = PolicySpec::preset("least_load").expect("a preset of this build");
    let aware = PolicySpec::preset("cache_aware").expect("a preset of this build");
    document.generation = 1;
    document.view = aware.view.clone();
    document.index = aware.index.clone();
    let next = aware.profiles.into_values().next();
    document
        .profiles
        .insert("zz-next".to_owned(), next.expect("the preset's profile"));
    let share = serde_json::json!({ "profile": "zz-next", "percent": SHARE });
    document.bindings[0].canary = serde_json::from_value(share).ok();
    assert!(document.bindings[0].canary.is_some());
    let (block, deepest) = (
        applied(&document).block_size(),
        document.view.max_block_hashes,
    );
    document.view.boundaries = (1..=deepest).map(|blocks| blocks * block).collect();
    document.index.entry("*".into()).or_default();
    for index in document.index.values_mut() {
        index.kind = spec::IndexKind::Hash;
    }
    applied(&document)
}

/// The first `count` seeds from 100 on the side of the draw that `canary`
/// names: the first value of the canary's stream of a seed, in a hundred,
/// stands under the share for a frame the canary takes.
fn seeds(canary: bool, count: usize) -> Vec<u64> {
    let drawn = |seed: u64| Draw::for_stage(seed, "canary").next_u64() % 100 < u64::from(SHARE);
    let side = (100..).filter(|&seed| drawn(seed) == canary);
    side.take(count).collect()
}

/// A frame the canary takes by its seed is named its holders, and its send
/// is kept: the canary's next frames of the prefix land on that worker,
/// though each lease on file books it. A frame the canary leaves is the
/// binding's own profile's, which reads no holder: it goes by load, to
/// another worker, and the record holds no place for that worker.
#[tokio::test]
async fn a_canarys_frame_is_named_its_holders_and_a_frame_it_leaves_is_named_none() {
    let mut bed = bed(Some(canary_holding()), true, (1, 8), []);
    let (takes, leaves) = (seeds(true, 3), seeds(false, 2));
    let sent = picked(&bed.ask(hashed(1, takes[0])).await);
    assert_eq!(sent_prefixes(&bed), Some(vec![sent]));
    for (id, &seed) in (2..).zip(&takes[1..]) {
        let returned = picked(&bed.ask(hashed(id, seed)).await);
        assert_eq!(returned, sent, "request {id}");
    }
    for (id, &seed) in (4..).zip(&leaves) {
        let other = picked(&bed.ask(hashed(id, seed)).await);
        assert_ne!(other, sent, "request {id}: the leases book that worker");
        assert_eq!(sent_prefixes(&bed), Some(vec![sent]), "request {id}");
    }
}
