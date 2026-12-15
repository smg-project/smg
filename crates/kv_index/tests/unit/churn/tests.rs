use super::*;

/// Two workers whose chains all share a first block, under a cap of twelve children per
/// run, one of them restarting cold every three hundred requests and taking the requests
/// until the next restart, so the other holds every live child when it goes cold: its first
/// store matches the shared block in the run at the cap and is declined past it, the shared
/// block placed for it and the rest not. Checked after every step, the index and the
/// reference agree (they did not while the generator took a declined store as nothing
/// stored; the worker's next store closed the gap within a request or two, so a sparser
/// check misses it).
#[test]
fn the_index_and_the_reference_agree_under_refusals() {
    let mut index = ShardedChainIndex::new(1, 8);
    index.lower_arena_cap(64);
    let mut reference = ReferenceIndexer::new();
    let cfg = ChurnConfig {
        workers: 2,
        chains: 60,
        min_chain_len: 2,
        max_chain_len: 2,
        share: 1.0,
        cache_blocks: 40,
        free_order: FreeOrder::TailFirst,
        decode_blocks: 0,
        decode_probability: 0.0,
        restart_every: 300,
        refill_requests: 300,
        seed: 7,
    };
    let mut churn = Churn::new(cfg, &index);
    let (mut refused, mut partial) = (0, 0);
    for _ in 0..6000 {
        let report = churn.step(&index, Some(&mut reference));
        refused += report.refused_blocks;
        partial += usize::from(report.stored_blocks > 0 && report.refused_blocks > 0);
        churn
            .check_exact(&index, &reference, 4)
            .expect("the index and the reference agree");
    }
    assert!(refused > 0, "the shape reaches the cap");
    assert!(
        partial > 0,
        "a store is declined past its placed leading block"
    );
}
