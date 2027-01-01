use std::sync::{Arc, Barrier};

use serde::Serialize;

use super::*;
use crate::crdt_kv::epoch_max_wins::{decode, encode, EpochCount};

fn new_engine(clock_start: u64) -> RateLimitEngine {
    let clock = Arc::new(LamportClock::new());
    clock.update(clock_start);
    RateLimitEngine::new(ReplicaId::new(), clock)
}

fn encodes_during<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = PRIOR_LIVE_ENCODES.with(std::cell::Cell::get);
    let out = f();
    let after = PRIOR_LIVE_ENCODES.with(std::cell::Cell::get);
    (out, after - before)
}

#[derive(Serialize)]
struct WireShard {
    live_points: Vec<(EpochCount, RateLimitVersion)>,
    tombstone_version: Option<RateLimitVersion>,
}

fn killing_shard_bytes(point_ts: u64, tombstone_ts: u64, replica: ReplicaId) -> Vec<u8> {
    let wire = WireShard {
        live_points: vec![(
            EpochCount { epoch: 1, count: 1 },
            RateLimitVersion::new(point_ts, replica),
        )],
        tombstone_version: Some(RateLimitVersion::new(tombstone_ts, replica)),
    };
    bincode::serialize(&wire).expect("serialize wire shard")
}

#[test]
fn put_local_skips_prior_encode_on_live_updates_and_preserves_return_parity() {
    let engine = new_engine(10);
    let key = "rl:tenant-a";

    let (ret, enc) = encodes_during(|| engine.put_local(key, vec![0xFF]));
    assert_eq!((ret, enc), (None, 0));

    let (ret, enc) = encodes_during(|| engine.put_local(key, encode(1, 5).to_vec()));
    assert_eq!((ret, enc), (None, 0));
    assert!(engine.entries.get(key).unwrap().tombstoned_at.is_none());
    assert_eq!(
        decode(&engine.get(key).unwrap()),
        Some(EpochCount { epoch: 1, count: 5 })
    );

    let (ret, enc) = encodes_during(|| engine.put_local(key, encode(1, 9).to_vec()));
    assert_eq!((ret, enc), (None, 0));
    let live_after_9 = engine.get(key).unwrap();
    assert_eq!(
        decode(&live_after_9),
        Some(EpochCount { epoch: 1, count: 9 })
    );

    let (ret, enc) = encodes_during(|| engine.put_local(key, encode(2, 1).to_vec()));
    assert_eq!((ret, enc), (None, 0));
    let live_epoch_2 = engine.get(key).unwrap();
    assert_eq!(
        decode(&live_epoch_2),
        Some(EpochCount { epoch: 2, count: 1 })
    );

    let (ret, enc) = encodes_during(|| engine.put_local(key, vec![1, 2, 3]));
    assert_eq!((ret, enc), (Some(live_epoch_2.clone()), 1));

    let (ret, enc) = encodes_during(|| engine.put_local(key, live_epoch_2.clone()));
    assert_eq!((ret, enc), (Some(live_epoch_2.clone()), 1));

    let kill_bytes = killing_shard_bytes(1, 1_000, ReplicaId::new());
    let (ret, enc) = encodes_during(|| engine.put_local(key, kill_bytes));
    assert_eq!((ret, enc), (Some(live_epoch_2), 1));
    assert!(!engine.contains_key(key));

    let (ret, enc) = encodes_during(|| engine.put_local(key, vec![0xAA]));
    assert_eq!((ret, enc), (None, 0));

    let (ret, enc) = encodes_during(|| engine.put_local(key, encode(3, 1).to_vec()));
    assert_eq!((ret, enc), (None, 0));
    assert!(!engine.contains_key(key));

    engine.clock.update(2_000);
    let (ret, enc) = encodes_during(|| engine.put_local(key, encode(3, 4).to_vec()));
    assert_eq!((ret, enc), (None, 0));
    assert_eq!(
        decode(&engine.get(key).unwrap()),
        Some(EpochCount { epoch: 3, count: 4 })
    );
}

#[test]
fn delete_local_skips_prior_encode_unless_displacing_live_entry() {
    let engine = new_engine(10);
    let key = "rl:tenant-b";
    let remote = ReplicaId::new();

    let (ret, enc) = encodes_during(|| engine.delete_local(key));
    assert_eq!((ret, enc), (None, 0));
    assert!(!engine.contains_key(key));

    let (ret, enc) = encodes_during(|| engine.delete_local(key));
    assert_eq!((ret, enc), (None, 0));

    let (_, enc) = encodes_during(|| {
        engine.apply_remote_ops(vec![
            Operation::insert(key.to_string(), encode(1, 3).to_vec(), 5, remote),
            Operation::insert(key.to_string(), encode(1, 7).to_vec(), 100, remote),
        ])
    });
    assert_eq!(enc, 0);

    let low_engine = new_engine(10);
    let (_, enc) = encodes_during(|| {
        low_engine.apply_remote_ops(vec![
            Operation::insert(key.to_string(), encode(1, 3).to_vec(), 5, remote),
            Operation::insert(key.to_string(), encode(1, 7).to_vec(), 100, remote),
        ])
    });
    assert_eq!(enc, 0);
    let (out, enc) = encodes_during(|| {
        low_engine.merge_remove(key, RateLimitVersion::new(50, low_engine.replica_id), true)
    });
    assert!(out.changed);
    assert_eq!((out.prior_live, enc), (None, 0));
    assert!(low_engine.contains_key(key));

    let (out, enc) = encodes_during(|| {
        low_engine.merge_remove(key, RateLimitVersion::new(40, low_engine.replica_id), true)
    });
    assert!(!out.changed);
    assert_eq!((out.prior_live, enc), (None, 0));

    let before_kill = engine.get(key).unwrap();
    let (ret, enc) = encodes_during(|| engine.delete_local(key));
    assert_eq!((ret, enc), (Some(before_kill), 1));
    assert!(!engine.contains_key(key));
}

#[test]
fn apply_remote_ops_never_encodes_prior_live_and_emits_exact_changes() {
    let engine = new_engine(1);
    let key = "rl:tenant-c";
    let peer = ReplicaId::new();

    engine.put_local(key, encode(1, 10).to_vec());
    let live_10 = engine.get(key).unwrap();

    let (diff, enc) = encodes_during(|| {
        engine.apply_remote_ops(vec![
            Operation::insert(key.to_string(), encode(1, 20).to_vec(), 50, peer),
            Operation::insert(key.to_string(), encode(2, 5).to_vec(), 60, peer),
            Operation::insert(key.to_string(), vec![0xFF], 65, peer),
            Operation::remove(key.to_string(), 40, peer),
        ])
    });
    assert_eq!(enc, 0);
    let live_after_batch = engine.get(key).unwrap();
    assert_eq!(
        decode(&live_after_batch),
        Some(EpochCount { epoch: 2, count: 5 })
    );
    assert_eq!(diff.len(), 1);
    assert_eq!(diff[0].key, key);
    assert_eq!(diff[0].value.as_ref(), Some(&live_after_batch));
    assert_ne!(live_10, live_after_batch);

    let (diff, enc) = encodes_during(|| {
        engine.apply_remote_ops(vec![Operation::remove(key.to_string(), 200, peer)])
    });
    assert_eq!(enc, 0);
    assert!(!engine.contains_key(key));
    assert_eq!(diff.len(), 1);
    assert_eq!(diff[0].key, key);
    assert_eq!(diff[0].value, None);

    engine.apply_remote_ops(vec![Operation::insert(
        key.to_string(),
        encode(3, 1).to_vec(),
        300,
        peer,
    )]);
    assert!(engine.contains_key(key));
    let kill_bytes = killing_shard_bytes(250, 400, peer);
    let (diff, enc) = encodes_during(|| {
        engine.apply_remote_ops(vec![Operation::insert(
            key.to_string(),
            kill_bytes,
            400,
            peer,
        )])
    });
    assert_eq!(enc, 0);
    assert!(!engine.contains_key(key));
    assert_eq!(diff.len(), 1);
    assert_eq!(diff[0].key, key);
    assert_eq!(diff[0].value, None);
}

#[test]
fn concurrent_puts_deletes_and_remote_batches_preserve_prior_bytes_and_convergence() {
    let engine = Arc::new(new_engine(1));
    let key = "rl:hot-key";
    engine.put_local(key, encode(1, 1).to_vec());

    let barrier = Arc::new(Barrier::new(4));
    std::thread::scope(|scope| {
        for tid in 0..4u64 {
            let eng = Arc::clone(&engine);
            let bar = Arc::clone(&barrier);
            scope.spawn(move || {
                let peer = ReplicaId::new();
                bar.wait();
                for step in 1..=64u64 {
                    match (tid + step) % 4 {
                        0 => {
                            let ret = eng.put_local(key, encode(step, (tid + 1) as i64).to_vec());
                            if let Some(bytes) = ret {
                                assert!(
                                    decode(&bytes).is_some(),
                                    "returned prior bytes must decode"
                                );
                            }
                        }
                        1 => {
                            let ret = eng.put_local(key, vec![0xDE, 0xAD]);
                            if let Some(bytes) = ret {
                                assert!(
                                    decode(&bytes).is_some(),
                                    "malformed put prior must decode"
                                );
                            }
                        }
                        2 => {
                            let ret = eng.delete_local(key);
                            if let Some(bytes) = ret {
                                assert!(decode(&bytes).is_some(), "delete prior must decode");
                            }
                        }
                        _ => {
                            let ts = step * 10 + tid;
                            let (_, enc) = encodes_during(|| {
                                eng.apply_remote_ops(vec![
                                    Operation::insert(
                                        key.to_string(),
                                        encode(step, (step * 2) as i64).to_vec(),
                                        ts,
                                        peer,
                                    ),
                                    Operation::remove(key.to_string(), ts.saturating_sub(5), peer),
                                ])
                            });
                            assert_eq!(enc, 0, "apply_remote_ops must never encode prior_live");
                        }
                    }
                }
            });
        }
    });

    assert!(engine.generation() > 0);
    if let Some(final_bytes) = engine.get(key) {
        assert!(decode(&final_bytes).is_some());
    }
}
