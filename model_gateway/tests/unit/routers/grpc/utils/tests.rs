use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use super::*;

/// On a runtime of one thread another task runs while a long output decodes:
/// it has had a turn before every chunk but the first, and none during an
/// output of one chunk. Decoded in one piece, the output holds the thread to
/// its end and the other task's turns stay at zero.
#[tokio::test(flavor = "current_thread")]
async fn another_task_runs_between_the_chunks_of_a_long_output() {
    let turns = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&turns);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test aborts the task before it ends"
    )]
    let other = tokio::spawn(async move {
        loop {
            counted.fetch_add(1, Ordering::Relaxed);
            tokio::task::yield_now().await;
        }
    });
    let ids = vec![7_u32; 4 * DECODE_CHUNK_TOKENS + 1];
    let mut chunks = Vec::new();
    let stopped = decode_in_chunks(&ids, |chunk| {
        chunks.push((chunk.len(), turns.load(Ordering::Relaxed)));
        Ok::<_, ()>(false)
    })
    .await;
    assert_eq!(stopped, Ok(false));
    let lens: Vec<usize> = chunks.iter().map(|(len, _)| *len).collect();
    let mut expected = vec![DECODE_CHUNK_TOKENS; 4];
    expected.push(1);
    assert_eq!(lens, expected, "every token once, a chunk at most a call");
    assert_eq!(chunks[0].1, 0, "nothing awaits before the first chunk");
    for pair in chunks.windows(2) {
        assert!(
            pair[1].1 > pair[0].1,
            "the other task had no turn between two chunks: {chunks:?}"
        );
    }

    // An output of one chunk never yields: no turn of the other task in it.
    let before = turns.load(Ordering::Relaxed);
    let stopped = decode_in_chunks(&ids[..DECODE_CHUNK_TOKENS], |_| Ok::<_, ()>(false)).await;
    assert_eq!(
        (stopped, turns.load(Ordering::Relaxed)),
        (Ok(false), before)
    );
    other.abort();
}

/// A stop ends the read at the chunk the decoder matched it in, and a failure
/// at the chunk that failed: the chunks after it are not read. No token, no
/// call.
#[tokio::test(flavor = "current_thread")]
async fn a_stop_or_a_failure_ends_the_read_at_its_chunk() {
    let ids = vec![7_u32; 3 * DECODE_CHUNK_TOKENS];
    let mut calls = 0;
    let stopped = decode_in_chunks(&ids, |_| {
        calls += 1;
        Ok::<_, ()>(calls == 2)
    })
    .await;
    assert_eq!((stopped, calls), (Ok(true), 2));

    let mut calls = 0;
    let failed = decode_in_chunks(&ids, |_| {
        calls += 1;
        if calls == 2 {
            Err("the second chunk")
        } else {
            Ok(false)
        }
    })
    .await;
    assert_eq!((failed, calls), (Err("the second chunk"), 2));

    let mut calls = 0;
    let stopped = decode_in_chunks(&[], |_| {
        calls += 1;
        Ok::<_, ()>(false)
    })
    .await;
    assert_eq!((stopped, calls), (Ok(false), 0));
}
