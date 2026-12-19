use super::{sglang, trtllm, vllm, ProtoGenerateComplete};
use crate::routers::grpc::utils::convert_generate_input_logprobs;

const LOGPROBS: [Option<f32>; 3] = [None, Some(-0.5), Some(-1.25)];
const IDS: [u32; 3] = [7, 8, 9];

/// The generate answer of the three prompt positions above: a null logprob
/// for the first, then each position's logprob, and every position's id.
fn generate_lists() -> Vec<Vec<Option<f64>>> {
    vec![
        vec![None, Some(7.0)],
        vec![Some(-0.5), Some(8.0)],
        vec![Some(-1.25), Some(9.0)],
    ]
}

/// A complete answer of each wire that sends prompt logprobs, the ranked
/// candidates of every position beside them (`k` a position).
fn completes(k: usize) -> [ProtoGenerateComplete; 3] {
    let vllm = ProtoGenerateComplete::Vllm(Box::new(vllm::GenerateComplete {
        input_logprobs: Some(vllm::InputLogProbs {
            token_logprobs: LOGPROBS
                .iter()
                .map(|&value| vllm::InputTokenLogProb { value })
                .collect(),
            token_ids: IDS.to_vec(),
            token_ids_logprobs: vec![],
            top_logprobs: IDS
                .iter()
                .map(|_| vllm::TopLogProbs {
                    values: vec![-1.0; k],
                    token_ids: (0..k as u32).collect(),
                })
                .collect(),
        }),
        ..Default::default()
    }));
    let sglang = ProtoGenerateComplete::Sglang(sglang::GenerateComplete {
        input_logprobs: Some(sglang::InputLogProbs {
            token_logprobs: LOGPROBS
                .iter()
                .map(|&value| sglang::InputTokenLogProb { value })
                .collect(),
            token_ids: IDS.to_vec(),
            top_logprobs: IDS
                .iter()
                .map(|_| sglang::TopLogProbs {
                    values: vec![-1.0; k],
                    token_ids: (0..k as u32).collect(),
                })
                .collect(),
        }),
        ..Default::default()
    });
    // That wire scores the first position too; the answer leaves it null.
    let trtllm = ProtoGenerateComplete::Trtllm(trtllm::GenerateComplete {
        prompt_logprobs: IDS
            .iter()
            .zip([-0.25, -0.5, -1.25])
            .map(|(&token_id, logprob)| trtllm::TokenLogprob {
                token_id,
                logprob,
                top_logprobs: Vec::new(),
            })
            .collect(),
        ..Default::default()
    });
    [vllm, sglang, trtllm]
}

#[test]
fn the_prompt_logprobs_of_every_wire_read_as_the_generate_lists() {
    for complete in completes(2) {
        let lists = complete
            .input_logprobs()
            .as_ref()
            .map(convert_generate_input_logprobs);
        assert_eq!(lists, Some(generate_lists()));
    }
    let empty = ProtoGenerateComplete::Trtllm(trtllm::GenerateComplete::default());
    assert!(empty.input_logprobs().is_none());
    let none = ProtoGenerateComplete::Vllm(Box::default());
    assert!(none.input_logprobs().is_none());
}

#[test]
fn prompt_logprobs_moved_out_read_alike_and_leave_none_behind() {
    for mut complete in completes(2) {
        let taken = complete.take_input_logprobs();
        assert_eq!(
            taken.as_ref().map(convert_generate_input_logprobs),
            Some(generate_lists())
        );
        assert!(complete.input_logprobs().is_none());
        assert!(complete.take_input_logprobs().is_none());
    }
}

/// Reading a complete answer's prompt logprobs into the generate answer
/// allocates what building those lists alone allocates: the wire's lists,
/// ranked candidates and all, are read where they stand, and moving them out
/// of an owned answer allocates nothing.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn reading_prompt_logprobs_copies_nothing_ahead_of_the_generate_lists() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let mut expected = Vec::new();
    let lists_alone = bytes_allocated_during(|| expected = generate_lists());
    for complete in completes(20) {
        let mut lists = None;
        let read = bytes_allocated_during(|| {
            lists = complete
                .input_logprobs()
                .as_ref()
                .map(convert_generate_input_logprobs);
        });
        assert_eq!(lists.as_ref(), Some(&expected));
        assert_eq!(read, lists_alone);
    }
    for mut complete in completes(20) {
        let mut taken = None;
        let moved = bytes_allocated_during(|| taken = complete.take_input_logprobs());
        assert!(taken.is_some());
        assert_eq!(moved, 0);
    }
}
