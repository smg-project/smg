use smg_grpc_client::{sglang_proto as sg, vllm_proto as vllm};

use super::super::*;

fn sg_chunk(
    index: u32,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u32,
) -> ProtoGenerateStreamChunk {
    ProtoGenerateStreamChunk::Sglang(sg::GenerateStreamChunk {
        index,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        reasoning_tokens,
        ..Default::default()
    })
}

fn sg_complete(
    index: u32,
    prompt_tokens: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u32,
    spec_accepted_tokens: u32,
    spec_draft_tokens: u32,
) -> ProtoGenerateComplete {
    ProtoGenerateComplete::Sglang(sg::GenerateComplete {
        index,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        reasoning_tokens,
        spec_accepted_tokens,
        spec_draft_tokens,
        ..Default::default()
    })
}

fn vllm_delta_chunk(index: u32, token_count: usize) -> ProtoGenerateStreamChunk {
    ProtoGenerateStreamChunk::Vllm(vllm::GenerateStreamChunk {
        index,
        token_ids: vec![1; token_count],
        ..Default::default()
    })
}

#[test]
fn chat_usage_saturates_overflowing_multi_choice_totals_and_recovers_exact_sum() {
    let mut usage = ChatStreamUsage::new(2);
    usage.reasoning_parsed = true;

    usage.record_complete(&sg_complete(
        0,
        12,
        4,
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX,
    ));
    usage.record_complete(&sg_complete(1, 12, 4, 100, 50, 25, 40));
    assert_eq!(usage.totals.completion, u32::MAX);
    assert_eq!(usage.totals.reasoning, u32::MAX);
    assert_eq!(usage.totals.spec_accepted, u32::MAX);
    assert_eq!(usage.totals.spec_drafted, Some(u32::MAX));

    usage.record_reasoning(0, u32::MAX);
    usage.record_reasoning(0, 5);
    usage.record_reasoning(1, 7);
    assert_eq!(usage.reasoning_parsed_total, u32::MAX);

    // Reducing choice 0 after saturation recovers the exact remaining sum without drift.
    usage.record_complete(&sg_complete(0, 12, 4, 10, 5, 2, 10));
    assert_eq!(usage.totals.completion, 110);
    assert_eq!(usage.totals.reasoning, 55);
    assert_eq!(usage.totals.spec_accepted, 27);
    assert_eq!(usage.totals.spec_drafted, Some(50));

    // Per-choice delta chunk accumulation saturates rather than overflowing u32.
    let mut delta = ChatStreamUsage::new(1);
    delta.record_chunk(&sg_chunk(0, 10, 0, u32::MAX - 1, 0));
    delta.record_chunk(&vllm_delta_chunk(0, 4));
    assert_eq!(delta.totals.completion, u32::MAX);
    assert!(delta.extra.is_none());
}

#[test]
fn generate_usage_saturates_overflowing_totals_and_tracks_completion_count() {
    let mut usage = GenerateStreamUsage::default();
    assert!(usage.is_whole(0));
    assert!(!usage.is_whole(1));

    // Index 0 stays inline with no extra HashMap allocation.
    assert_eq!(usage.record_chunk(&vllm_delta_chunk(0, 2)), 2);
    assert_eq!(usage.record_chunk(&vllm_delta_chunk(0, 3)), 5);
    assert!(usage.extra.is_none());
    assert_eq!(usage.completion_total(), 5);

    assert_eq!(usage.record_complete(&sg_complete(0, 16, 8, 5, 9, 0, 0)), 5);
    assert!(usage.extra.is_none());
    assert!(usage.is_whole(0));
    assert!(usage.is_whole(1));
    assert!(!usage.is_whole(2));
    assert_eq!(usage.counts().reasoning, 5);
    assert_eq!(usage.counts().prompt, 16);
    assert_eq!(usage.counts().cached, 8);

    // Duplicate complete for index 0 does not double-count completed choices.
    assert_eq!(usage.record_complete(&sg_complete(0, 16, 8, 5, 4, 0, 0)), 5);
    assert_eq!(usage.completed_count, 1);
    assert!(!usage.is_whole(2));
    assert_eq!(usage.counts().reasoning, 4);

    // Multi-choice (n=4) with out-of-order and chunkless complete.
    assert_eq!(usage.record_chunk(&vllm_delta_chunk(1, 6)), 6);
    assert_eq!(
        usage.record_complete(&sg_complete(1, 16, 10, 6, 3, 0, 0)),
        6
    );
    assert!(usage.is_whole(1));
    assert!(usage.is_whole(2));
    assert!(!usage.is_whole(3));
    assert_eq!(usage.record_complete(&sg_complete(2, 16, 6, 0, 2, 0, 0)), 0);
    assert_eq!(usage.record_chunk(&vllm_delta_chunk(3, 4)), 4);
    assert_eq!(usage.record_complete(&sg_complete(3, 16, 4, 4, 2, 0, 0)), 4);
    assert!(usage.is_whole(4));
    assert!(!usage.is_whole(5));
    assert_eq!(usage.completion_total(), 15);
    assert_eq!(usage.counts().reasoning, 9);
    assert_eq!(usage.counts().cached, 10);

    // Overflowing per-choice delta and cross-choice sums saturate to u32::MAX.
    let mut sat = GenerateStreamUsage::default();
    sat.first.completion = u32::MAX - 2;
    assert_eq!(sat.record_chunk(&vllm_delta_chunk(0, 5)), u32::MAX);
    assert_eq!(
        sat.record_complete(&sg_complete(0, 10, 0, u32::MAX, u32::MAX, 0, 0)),
        u32::MAX
    );
    assert_eq!(sat.record_chunk(&vllm_delta_chunk(1, 10)), 10);
    assert_eq!(
        sat.record_complete(&sg_complete(1, 10, 0, 10, 10, 0, 0)),
        10
    );
    assert_eq!(sat.completion_total(), u32::MAX);
    assert_eq!(sat.counts().reasoning, u32::MAX);
}

#[test]
fn single_choice_chat_usage_keeps_extra_unallocated_and_matches_zero_and_multi_choice_parity() {
    // n == 0: neither first nor extra allocated; receiving only index 1 has no phantom choice 0.
    let mut zero = ChatStreamUsage::new(0);
    assert!(zero.first.is_none());
    assert!(zero.extra.is_none());
    zero.record_complete(&sg_complete(1, 10, 2, 7, 1, 2, 3));
    assert!(zero.first.is_none());
    assert_eq!(zero.extra.as_ref().map(HashMap::len), Some(1));
    assert_eq!(zero.totals.completion, 7);
    assert_eq!(zero.totals.spec_drafted, Some(3));

    // n == 1: first pre-allocated inline, extra stays None across all chunks and complete.
    let mut single = ChatStreamUsage::new(1);
    single.reasoning_parsed = true;
    assert!(single.first.is_some());
    assert!(single.extra.is_none());
    CHOICES_WALKED.set(0);
    for c in 1..=64 {
        single.record_chunk(&sg_chunk(0, 20, 6, c, c / 2));
        single.record_reasoning(0, 1);
    }
    assert_eq!(CHOICES_WALKED.get(), 0);
    single.record_complete(&sg_complete(0, 20, 6, 64, 32, 4, 6));
    assert!(single.extra.is_none());
    assert_eq!(CHOICES_WALKED.get(), 1);
    let snap = single.snapshot(0, None);
    assert_eq!(snap.prompt_tokens, 20);
    assert_eq!(snap.completion_tokens, 64);
    assert_eq!(single.reasoning_parsed_total, 64);
    assert_eq!(single.totals.spec_drafted, Some(6));

    // n == 2 and n == 4: unseen expected choice invalidates partial spec_drafted, and decreases re-walk max.
    for n in [2u32, 4] {
        let mut multi = ChatStreamUsage::new(n);
        assert!(multi.first.is_some());
        assert_eq!(
            multi.extra.as_ref().map(HashMap::len),
            Some((n - 1) as usize)
        );
        multi.record_complete(&sg_complete(0, 30, 12, 10, 2, 2, 4));
        assert_eq!(multi.totals.spec_drafted, None);
        for idx in 1..n {
            multi.record_complete(&sg_complete(idx, 20, 8, 10, 2, 2, 4));
        }
        assert_eq!(multi.totals.spec_drafted, Some(4 * n));
        assert_eq!(multi.totals.completion, 10 * n);
        assert_eq!(multi.totals.prompt, 30);
        assert_eq!(multi.totals.cached, 12);
        // Dropping choice 0's prompt and cached forces a re-walk to remaining max (20, 8).
        multi.record_chunk(&sg_chunk(0, 15, 4, 10, 2));
        assert_eq!(multi.totals.prompt, 20);
        assert_eq!(multi.totals.cached, 8);
    }
}
