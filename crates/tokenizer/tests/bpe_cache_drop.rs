#![expect(clippy::expect_used, reason = "a test that stops on a broken setup")]
#![expect(
    clippy::print_stdout,
    reason = "the bytes each dropped tokenizer left behind are the test's finding"
)]

mod common;

use std::{
    sync::{atomic::Ordering, mpsc, Arc, Mutex, MutexGuard, PoisonError},
    thread,
};

use common::counting_alloc::{Counting, LIVE};
use llm_tokenizer::{traits::Encoder, HuggingFaceTokenizer};
use tokenizers::Tokenizer;

#[global_allocator]
static GLOBAL: Counting = Counting;

const THREADS: usize = 4;
const WORDS: usize = 2_000;
const CYCLES: usize = 5;
const LEFT_BEHIND_MAX: usize = THREADS * 8 * 1024;

fn byte_level_bpe() -> Tokenizer {
    common::byte_level_bpe(&[], &["<|endoftext|>"])
}

fn word(i: usize) -> String {
    let mut word = String::with_capacity(12);
    let mut rest = i;
    for _ in 0..12 {
        word.push((b'a' + (rest % 26) as u8) as char);
        rest /= 26;
    }
    if i % 2 == 1 {
        word = word.repeat(8);
    }
    word
}

/// Serializes the tests, setup included: they read one allocator count, and a tokenizer another
/// test builds meanwhile would read as bytes the counting test's threads kept.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn leaves_nothing_behind(
    _one_at_a_time: &MutexGuard<'_, ()>,
    load: impl Fn() -> HuggingFaceTokenizer,
) {
    let (done, reports) = mpsc::channel::<()>();
    let workers: Vec<_> = (0..THREADS)
        .map(|thread| {
            let (jobs, tokenizers) = mpsc::channel::<Arc<HuggingFaceTokenizer>>();
            let done = done.clone();
            let handle = thread::spawn(move || {
                while let Ok(tokenizer) = tokenizers.recv() {
                    for i in 0..WORDS {
                        let text = word(thread * WORDS + i);
                        let encoding = tokenizer.encode(&text, false).expect("an encode");
                        assert_eq!(encoding.token_ids().len(), text.len(), "one id per letter");
                    }
                    drop(tokenizer);
                    done.send(()).expect("the test is waiting");
                }
            });
            (jobs, handle)
        })
        .collect();

    let mut left_behind = Vec::with_capacity(CYCLES);
    for _ in 0..CYCLES {
        let before = LIVE.load(Ordering::Relaxed);
        let tokenizer = Arc::new(load());
        for (jobs, _) in &workers {
            jobs.send(Arc::clone(&tokenizer)).expect("a live worker");
        }
        for _ in 0..THREADS {
            reports.recv().expect("a worker's report");
        }
        assert_eq!(Arc::strong_count(&tokenizer), 1, "every worker let go");
        drop(tokenizer);
        left_behind.push(LIVE.load(Ordering::Relaxed).saturating_sub(before));
    }
    for (jobs, handle) in workers {
        drop(jobs);
        handle.join().expect("a worker's end");
    }

    println!("bytes the {THREADS} threads kept of each dropped tokenizer: {left_behind:?}");
    // The first tokenizer pays each thread's one-time tables; the rest must
    // leave nothing but the model's empty per-thread slot.
    assert!(
        left_behind
            .iter()
            .skip(1)
            .all(|&bytes| bytes < LEFT_BEHIND_MAX),
        "the {THREADS} threads kept {left_behind:?} bytes of the dropped tokenizers"
    );
}

#[test]
fn a_dropped_tokenizer_leaves_nothing_on_the_threads_that_encoded_with_it() {
    let one_at_a_time = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    leaves_nothing_behind(&one_at_a_time, || {
        HuggingFaceTokenizer::from_tokenizer(byte_level_bpe())
    });
}

#[test]
fn a_dropped_tokenizer_read_from_a_file_leaves_nothing_on_the_threads_either() {
    let one_at_a_time = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("tokenizer.json");
    std::fs::write(
        &path,
        byte_level_bpe()
            .to_string(false)
            .expect("the tokenizer serializes"),
    )
    .expect("the tokenizer file");
    let path = path.to_str().expect("a utf-8 path").to_string();
    leaves_nothing_behind(&one_at_a_time, move || {
        HuggingFaceTokenizer::from_file(&path).expect("the tokenizer loads")
    });
}
