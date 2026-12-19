use std::{
    cell::RefCell,
    sync::atomic::{AtomicUsize, Ordering},
};

use llm_tokenizer::mock::MockTokenizer;
use smg_grpc_client::{trtllm_proto as trtllm, vllm_proto as vllm};

use super::*;
use crate::routers::grpc::utils::DECODE_CHUNK_TOKENS;

/// Two tokens; the engine reports the chosen token and one runner-up as
/// alternatives for each, whether or not alternatives were requested.
fn proto() -> vllm::OutputLogProbs {
    vllm::OutputLogProbs {
        token_logprobs: vec![-0.1, -0.2],
        token_ids: vec![1, 2],
        top_logprobs: vec![
            vllm::TopLogProbs {
                values: vec![-0.1, -1.5],
                token_ids: vec![1, 3],
            },
            vllm::TopLogProbs {
                values: vec![-0.2, -1.6],
                token_ids: vec![2, 4],
            },
        ],
    }
}

/// The same two tokens on the wire that keeps one record per position.
fn records() -> Vec<trtllm::TokenLogprob> {
    let candidate = |token_id, logprob| trtllm::TopLogprob { token_id, logprob };
    vec![
        trtllm::TokenLogprob {
            token_id: 1,
            logprob: -0.1,
            top_logprobs: vec![candidate(1, -0.1), candidate(3, -1.5)],
        },
        trtllm::TokenLogprob {
            token_id: 2,
            logprob: -0.2,
            top_logprobs: vec![candidate(2, -0.2), candidate(4, -1.6)],
        },
    ]
}

#[test]
fn prompt_logprobs_require_one_complete_aligned_and_finite_reply() {
    let spec = GenerateResponseSpec {
        return_logprob: true,
        return_prompt_token_ids: false,
        token_ids_logprob_rows: Some(Arc::from([vec![11, 5, 11], vec![]])),
        logprob_start_len: 0,
        input_ids: Some(Arc::from([10, 11, 12])),
        expected_choices: 1,
    };
    let valid = vllm::GenerateComplete {
        finish_reason: "length".into(),
        prompt_tokens: 3,
        input_logprobs: Some(vllm::InputLogProbs {
            token_logprobs: [None, Some(-0.0), Some(-1.0)]
                .map(|value| vllm::InputTokenLogProb { value })
                .to_vec(),
            token_ids: vec![10, 11, 12],
            token_ids_logprobs: vec![
                Default::default(),
                vllm::TopLogProbs {
                    values: vec![-0.0, -7.5, -0.0],
                    token_ids: vec![],
                },
                Default::default(),
            ],
            ..Default::default()
        }),
        ..Default::default()
    };
    let complete = |reply| ProtoGenerateComplete::Vllm(Box::new(reply));
    let convert = |replies: &[_]| convert_generate_input_token_ids_logprobs(replies, &spec);
    let good = complete(valid.clone());
    assert!(convert(std::slice::from_ref(&good)).is_ok());
    assert_eq!(
        convert(&[good.clone(), good]).unwrap_err(),
        "expected one completion"
    );
    let invalid = |change: fn(&mut _), reason: &str| {
        let mut reply = valid.clone();
        change(&mut reply);
        assert_eq!(convert(&[complete(reply)]).unwrap_err(), reason);
    };
    invalid(
        |reply| reply.index = 1,
        "unexpected completion index or finish reason",
    );
    invalid(
        |reply| reply.finish_reason = "abort".into(),
        "unexpected completion index or finish reason",
    );
    invalid(
        |reply| reply.prompt_tokens = 2,
        "prompt token count mismatch",
    );
    invalid(
        |reply| reply.cached_tokens = 4,
        "cached token count exceeds prompt length",
    );
    invalid(|reply| reply.output_ids.push(1), "unexpected output tokens");
    invalid(
        |reply| reply.completion_tokens = 1,
        "unexpected output tokens",
    );
    invalid(
        |reply| reply.input_logprobs = None,
        "missing or incompatible prompt logprobs",
    );
    let invalid_prompt = |change: fn(&mut _), reason: &str| {
        let mut reply = valid.clone();
        change(reply.input_logprobs.as_mut().unwrap());
        assert_eq!(convert(&[complete(reply)]).unwrap_err(), reason);
    };
    invalid_prompt(|p| p.token_ids.push(13), "prompt token ids mismatch");
    invalid_prompt(|p| p.token_ids[1] = 2, "prompt token ids mismatch");
    invalid_prompt(
        |p| p.token_logprobs.push(Default::default()),
        "prompt logprob count mismatch",
    );
    invalid_prompt(
        |p| p.token_ids_logprobs.push(Default::default()),
        "prompt row count mismatch",
    );
    invalid_prompt(
        |p| p.token_logprobs[0].value = Some(0.0),
        "unexpected score at the first position",
    );
    invalid_prompt(
        |p| p.token_ids_logprobs[0].values.push(1.0),
        "unexpected score at the first position",
    );
    invalid_prompt(
        |p| p.token_logprobs[2].value = None,
        "missing prompt logprob",
    );
    invalid_prompt(
        |p| p.token_logprobs[2].value = Some(f32::NAN),
        "non-finite prompt logprob",
    );
    invalid_prompt(
        |p| p.token_ids_logprobs[2].values.push(-1.0),
        "prompt row width mismatch",
    );
    invalid_prompt(
        |p| p.token_ids_logprobs[1].values[1] = f32::NEG_INFINITY,
        "non-finite selected logprob",
    );
    invalid_prompt(
        |p| p.token_ids_logprobs[1].values[2] = 0.0,
        "selected logprob differs from prompt logprob",
    );
}

#[test]
fn the_record_layout_reads_as_the_columns_do() {
    let proto = proto();
    let records = records();
    let columns = convert_proto_logprobs(ProtoOutputLogProbs::Vllm(&proto), None, |id| {
        format!("t{id}")
    });
    let per_position = convert_proto_logprobs(ProtoOutputLogProbs::Trtllm(&records), None, |id| {
        format!("t{id}")
    });
    assert_eq!(
        serde_json::to_value(&columns).unwrap(),
        serde_json::to_value(&per_position).unwrap()
    );
    assert_eq!(
        convert_generate_output_logprobs(ProtoOutputLogProbs::Vllm(&proto)),
        convert_generate_output_logprobs(ProtoOutputLogProbs::Trtllm(&records))
    );
    assert_eq!(
        convert_generate_output_logprobs(ProtoOutputLogProbs::Vllm(&proto)),
        vec![
            vec![Some(f64::from(-0.1_f32)), Some(1.0)],
            vec![Some(f64::from(-0.2_f32)), Some(2.0)]
        ]
    );
}

/// Two positions with twenty candidates each on the wire; what the
/// conversion decodes is the chosen token and the requested candidates,
/// not the engine's list.
#[test]
fn only_the_requested_candidates_are_decoded() {
    use std::cell::Cell;
    let wide = vllm::OutputLogProbs {
        token_logprobs: vec![-0.1, -0.2],
        token_ids: vec![1, 2],
        top_logprobs: (0..2u32)
            .map(|position| vllm::TopLogProbs {
                values: (0..20).map(|k| -(f32::from(k as u8) + 0.5)).collect(),
                token_ids: (0..20).map(|k| 100 + position * 20 + k).collect(),
            })
            .collect(),
    };
    let decoded_at = |requested: Option<usize>| {
        let decodes = Cell::new(0usize);
        let logprobs = convert_proto_logprobs(ProtoOutputLogProbs::Vllm(&wide), requested, |id| {
            decodes.set(decodes.get() + 1);
            format!("t{id}")
        });
        let ChatLogProbs::Detailed {
            content: Some(items),
            ..
        } = logprobs
        else {
            panic!("detailed logprobs expected");
        };
        let kept: Vec<Vec<String>> = items
            .iter()
            .map(|item| item.top_logprobs.iter().map(|t| t.token.clone()).collect())
            .collect();
        (decodes.get(), kept)
    };
    let (none, kept) = decoded_at(Some(0));
    assert_eq!(
        (none, kept),
        (2, vec![vec![], vec![]]),
        "the chosen tokens alone"
    );
    let (one, kept) = decoded_at(Some(1));
    assert_eq!(one, 4, "one candidate per position besides the token");
    assert_eq!(
        kept,
        vec![vec!["t100".to_string()], vec!["t120".to_string()]]
    );
    let (five, kept) = decoded_at(Some(5));
    assert_eq!(five, 12, "five candidates per position besides the token");
    assert_eq!(kept[0], ["t100", "t101", "t102", "t103", "t104"]);
    assert_eq!(kept[1][4], "t124");
    let (all, kept) = decoded_at(None);
    assert_eq!(
        all, 42,
        "every candidate the engine sent, when no count is given"
    );
    assert_eq!(kept[1].len(), 20);
    let (more_than_sent, kept) = decoded_at(Some(50));
    assert_eq!(
        (more_than_sent, kept[0].len()),
        (42, 20),
        "a count above the list is the list"
    );
}

/// The chat converter hands the request's `top_logprobs` to the one rule:
/// the candidates per position are the request's count, none when it
/// named none, and the engine's surplus stays behind.
#[test]
fn the_chat_converter_keeps_the_requested_candidates_per_position() {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let four_per_position = vllm::OutputLogProbs {
        token_logprobs: vec![-0.1, -0.2],
        token_ids: vec![1, 2],
        top_logprobs: (0..2u32)
            .map(|position| vllm::TopLogProbs {
                values: (0..4).map(|k| -(f32::from(k as u8) + 0.5)).collect(),
                token_ids: (0..4).map(|k| 10 + position * 4 + k).collect(),
            })
            .collect(),
    };
    for (top_logprobs, expected) in [(None, 0), (Some(0), 0), (Some(1), 1), (Some(3), 3)] {
        let logprobs = convert_proto_to_openai_logprobs(
            ProtoOutputLogProbs::Vllm(&four_per_position),
            &tokenizer,
            top_logprobs,
        );
        let ChatLogProbs::Detailed {
            content: Some(items),
            ..
        } = logprobs
        else {
            panic!("detailed logprobs expected");
        };
        let per_position: Vec<usize> = items.iter().map(|item| item.top_logprobs.len()).collect();
        assert_eq!(
            per_position,
            vec![expected; 2],
            "top_logprobs {top_logprobs:?}"
        );
    }
}

#[test]
fn the_chat_candidate_list_is_sized_from_the_kept_candidates() {
    // A list collected from the candidates would start at four entries for
    // one to three of them; one and two keep exactly their room, and three
    // keep the room of four.
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let four_per_position = vllm::OutputLogProbs {
        token_logprobs: vec![-0.1, -0.2],
        token_ids: vec![1, 2],
        top_logprobs: (0..2u32)
            .map(|position| vllm::TopLogProbs {
                values: (0..4).map(|k| -(f32::from(k as u8) + 0.5)).collect(),
                token_ids: (0..4).map(|k| 10 + position * 4 + k).collect(),
            })
            .collect(),
    };
    for (top_logprobs, room) in [(Some(1), 1), (Some(2), 2), (Some(3), 4), (Some(9), 4)] {
        let logprobs = convert_proto_to_openai_logprobs(
            ProtoOutputLogProbs::Vllm(&four_per_position),
            &tokenizer,
            top_logprobs,
        );
        let ChatLogProbs::Detailed {
            content: Some(items),
            ..
        } = logprobs
        else {
            panic!("detailed logprobs expected");
        };
        let capacities: Vec<usize> = items
            .iter()
            .map(|item| item.top_logprobs.capacity())
            .collect();
        assert_eq!(capacities, vec![room; 2], "top_logprobs {top_logprobs:?}");
    }
}

fn alternatives(top_logprobs: Option<u32>) -> Vec<Vec<String>> {
    let proto = proto();
    let logprobs = convert_proto_logprobs(
        ProtoOutputLogProbs::Vllm(&proto),
        Some(top_logprobs.unwrap_or(0) as usize),
        |id| format!("t{id}"),
    );
    let ChatLogProbs::Detailed {
        content: Some(items),
        ..
    } = logprobs
    else {
        panic!("detailed logprobs expected");
    };
    assert_eq!(items[0].token, "t1");
    assert_eq!(items[1].logprob, -0.2);
    items
        .iter()
        .map(|item| item.top_logprobs.iter().map(|t| t.token.clone()).collect())
        .collect()
}

#[test]
fn the_logprobs_object_carries_content_and_refusal() {
    let mut proto = proto();
    proto.top_logprobs[0].values[0] = -0.5;
    let value = serde_json::to_value(convert_proto_logprobs(
        ProtoOutputLogProbs::Vllm(&proto),
        None,
        |id| format!("é{id}"),
    ))
    .expect("serialize");
    assert_eq!(value["content"][0]["token"], "é1", "{value}");
    assert_eq!(
        value["content"][0]["top_logprobs"][0],
        serde_json::json!({"token": "é1", "logprob": -0.5, "bytes": [195, 169, 49]})
    );
    assert_eq!(
        value.get("refusal"),
        Some(&serde_json::Value::Null),
        "{value}"
    );
}

#[test]
fn top_logprobs_are_empty_unless_requested() {
    assert_eq!(alternatives(None), vec![Vec::<String>::new(), Vec::new()]);
    assert_eq!(
        alternatives(Some(0)),
        vec![Vec::<String>::new(), Vec::new()]
    );
}

#[test]
fn top_logprobs_are_capped_at_the_requested_count() {
    assert_eq!(alternatives(Some(1)), vec![vec!["t1"], vec!["t2"]]);
    assert_eq!(
        alternatives(Some(2)),
        vec![vec!["t1", "t3"], vec!["t2", "t4"]]
    );
    assert_eq!(
        alternatives(Some(5)),
        vec![vec!["t1", "t3"], vec!["t2", "t4"]]
    );
}

fn pairs(entries: &[(&str, f32)]) -> HashMap<String, f32> {
    entries
        .iter()
        .map(|(token, logprob)| (token.to_string(), *logprob))
        .collect()
}

/// The legacy shape of the same two tokens: one entry per position in
/// each of the four lists, the candidates keyed by text, the offsets
/// counting the tokens' characters from where the count stood, and the
/// count moved past them for the next chunk.
#[test]
fn completion_logprobs_list_tokens_candidates_and_offsets() {
    let proto = proto();
    let mut offset = 0;
    let logprobs = completion_logprobs(ProtoOutputLogProbs::Vllm(&proto), 1, &mut offset, |id| {
        format!("t{id}")
    });
    assert_eq!(logprobs.tokens, vec!["t1", "t2"]);
    assert_eq!(logprobs.token_logprobs, vec![Some(-0.1), Some(-0.2)]);
    assert_eq!(
        logprobs.top_logprobs,
        vec![
            Some(pairs(&[("t1", -0.1), ("t3", -1.5)])),
            Some(pairs(&[("t2", -0.2), ("t4", -1.6)]))
        ]
    );
    assert_eq!(logprobs.text_offset, vec![0, 2]);
    assert_eq!(offset, 4);
    let next = completion_logprobs(ProtoOutputLogProbs::Vllm(&proto), 1, &mut offset, |id| {
        format!("t{id}")
    });
    assert_eq!(next.text_offset, vec![4, 6]);
    assert_eq!(
        completion_logprobs(ProtoOutputLogProbs::Trtllm(&records()), 1, &mut 0, |id| {
            format!("t{id}")
        })
        .top_logprobs,
        logprobs.top_logprobs
    );
}

/// `logprobs: k` keeps up to `k + 1` candidates per position: the sampled
/// token's entry beside the `k` the request asked for, never more than
/// the engine ranked.
#[test]
fn completion_candidates_are_capped_at_one_more_than_requested() {
    let candidates = |top_logprobs: u32| -> Vec<Vec<String>> {
        let proto = proto();
        completion_logprobs(
            ProtoOutputLogProbs::Vllm(&proto),
            top_logprobs,
            &mut 0,
            |id| format!("t{id}"),
        )
        .top_logprobs
        .iter()
        .map(|top| {
            let mut texts: Vec<String> = top.iter().flatten().map(|(t, _)| t.clone()).collect();
            texts.sort();
            texts
        })
        .collect()
    };
    assert_eq!(candidates(0), vec![vec!["t1"], vec!["t2"]]);
    assert_eq!(candidates(1), vec![vec!["t1", "t3"], vec!["t2", "t4"]]);
    assert_eq!(candidates(5), vec![vec!["t1", "t3"], vec!["t2", "t4"]]);
}

/// A row that repeats the sampled token's id fills no second slot with
/// it, and two ids that decode to one text share the entry, the later
/// value standing, as the engine's own server keys its map.
#[test]
fn completion_candidates_hold_one_entry_per_id_and_per_text() {
    let proto = vllm::OutputLogProbs {
        token_logprobs: vec![-0.1],
        token_ids: vec![1],
        top_logprobs: vec![vllm::TopLogProbs {
            values: vec![-0.1, -0.1, -1.5, -2.5, -3.5],
            token_ids: vec![1, 1, 3, 4, 5],
        }],
    };
    let logprobs = completion_logprobs(ProtoOutputLogProbs::Vllm(&proto), 2, &mut 0, |id| {
        if id == 4 {
            "t3".to_string()
        } else {
            format!("t{id}")
        }
    });
    assert_eq!(
        logprobs.top_logprobs,
        vec![Some(pairs(&[("t1", -0.1), ("t3", -2.5)]))]
    );
}

/// The sampled token's entry is always there, as the public API returns
/// it: a row that does not rank it, or no row at all (`logprobs: 0` on a
/// wire that sends none), still yields it, and it counts toward the cap.
#[test]
fn completion_candidates_always_hold_the_sampled_token() {
    let proto = vllm::OutputLogProbs {
        token_logprobs: vec![-0.1, -0.2],
        token_ids: vec![1, 2],
        top_logprobs: vec![
            vllm::TopLogProbs {
                values: vec![-1.5, -2.5],
                token_ids: vec![3, 4],
            },
            vllm::TopLogProbs {
                values: vec![],
                token_ids: vec![],
            },
        ],
    };
    let one = completion_logprobs(ProtoOutputLogProbs::Vllm(&proto), 1, &mut 0, |id| {
        format!("t{id}")
    });
    assert_eq!(
        one.top_logprobs,
        vec![
            Some(pairs(&[("t1", -0.1), ("t3", -1.5)])),
            Some(pairs(&[("t2", -0.2)]))
        ]
    );
    let none = completion_logprobs(ProtoOutputLogProbs::Vllm(&proto), 0, &mut 0, |id| {
        format!("t{id}")
    });
    assert_eq!(
        none.top_logprobs,
        vec![Some(pairs(&[("t1", -0.1)])), Some(pairs(&[("t2", -0.2)]))]
    );
}

/// `count` scored positions on the column layout, three candidates each, the
/// sampled token the first of them.
fn long_proto(count: u16) -> vllm::OutputLogProbs {
    let ids = || (0..count).map(u32::from);
    vllm::OutputLogProbs {
        token_logprobs: (0..count).map(|nth| -f32::from(nth % 13) / 8.0).collect(),
        token_ids: ids().map(|id| id % 97).collect(),
        top_logprobs: ids()
            .map(|id| vllm::TopLogProbs {
                values: vec![-0.5, -1.5, -2.5],
                token_ids: vec![id % 97, (id + 1) % 89, (id + 2) % 83],
            })
            .collect(),
    }
}

/// Four chunks of positions and one more.
const LONG: u16 = 4 * DECODE_CHUNK_TOKENS as u16 + 1;

/// A whole answer's rows built a chunk at a time are the rows one call
/// builds: the tokens, their logprobs, each position's candidates and the
/// offsets, as fields and as the answer's JSON, and the offset ends where
/// the one call leaves it.
#[tokio::test(flavor = "current_thread")]
async fn a_whole_answers_rows_in_chunks_are_the_rows_of_one_call() {
    let proto = long_proto(LONG);
    let view = ProtoOutputLogProbs::Vllm(&proto);
    let decode = |id: u32| format!("t{id}");
    let (mut one_offset, mut chunked_offset) = (5, 5);
    let one = completion_logprobs(view, 2, &mut one_offset, decode);
    let chunked = completion_logprobs_in_chunks(view, 2, &mut chunked_offset, decode).await;
    assert_eq!(chunked.tokens.len(), usize::from(LONG));
    assert_eq!(
        (
            &chunked.tokens,
            &chunked.token_logprobs,
            &chunked.top_logprobs,
            &chunked.text_offset,
            chunked_offset
        ),
        (
            &one.tokens,
            &one.token_logprobs,
            &one.top_logprobs,
            &one.text_offset,
            one_offset
        ),
    );
    let json = serde_json::to_value(&chunked).ok();
    assert!(json.is_some() && json == serde_json::to_value(&one).ok());
}

/// Another task of the runtime that counts its own turns until the case
/// aborts it.
fn counted_turns() -> (Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
    let turns = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&turns);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case aborts the task before it ends"
    )]
    let other = tokio::spawn(async move {
        loop {
            counted.fetch_add(1, Ordering::Relaxed);
            tokio::task::yield_now().await;
        }
    });
    (turns, other)
}

/// On a runtime of one thread another task has a turn between two chunks of
/// a whole answer's rows: at most a chunk of rows is built between two
/// yields, none before the first, and an answer of one chunk never yields.
/// Built in one call, all the rows fall in one stretch.
#[tokio::test(flavor = "current_thread")]
async fn at_most_a_chunk_of_rows_is_built_between_two_yields() {
    let (turns, other) = counted_turns();
    let proto = long_proto(LONG);
    // `logprobs: 0` decodes the sampled token alone: one decode a row, each
    // noted with the other task's turns so far.
    let rows = RefCell::new(Vec::new());
    let decode = |id: u32| {
        rows.borrow_mut().push(turns.load(Ordering::Relaxed));
        format!("t{id}")
    };
    let view = ProtoOutputLogProbs::Vllm(&proto);
    let logprobs = completion_logprobs_in_chunks(view, 0, &mut 0, decode).await;
    assert_eq!(logprobs.tokens.len(), usize::from(LONG));
    let rows = rows.into_inner();
    let built: Vec<usize> = rows.chunk_by(|a, b| a == b).map(<[usize]>::len).collect();
    let mut expected = vec![DECODE_CHUNK_TOKENS; 4];
    expected.push(1);
    assert_eq!(built, expected, "the rows built between two yields");
    assert_eq!(rows[0], 0, "nothing awaits before the first chunk");

    // An answer of one chunk never yields: no turn of the other task in it.
    let before = turns.load(Ordering::Relaxed);
    let short = long_proto(DECODE_CHUNK_TOKENS as u16);
    let view = ProtoOutputLogProbs::Vllm(&short);
    let logprobs = completion_logprobs_in_chunks(view, 0, &mut 0, |id| format!("t{id}")).await;
    assert_eq!(
        (logprobs.tokens.len(), turns.load(Ordering::Relaxed)),
        (DECODE_CHUNK_TOKENS, before)
    );
    other.abort();
}

/// A whole chat answer's rows built a chunk at a time are the rows one call
/// builds, one a position, as the answer's JSON.
#[tokio::test(flavor = "current_thread")]
async fn a_whole_chat_answers_rows_in_chunks_are_the_rows_of_one_call() {
    let proto = long_proto(LONG);
    let view = ProtoOutputLogProbs::Vllm(&proto);
    let decode = |id: u32| format!("t{id}");
    let one = serde_json::to_value(convert_proto_logprobs(view, Some(2), decode)).ok();
    let chunked = chat_logprobs_in_chunks(view, Some(2), decode).await;
    let ChatLogProbs::Detailed {
        content: Some(rows),
        ..
    } = &chunked
    else {
        panic!("the rows of the chat answer");
    };
    assert_eq!(rows.len(), usize::from(LONG));
    let json = serde_json::to_value(&chunked).ok();
    assert!(json.is_some() && json == one);
}

/// The same turns for a whole chat answer's rows: at most a chunk of them is
/// built between two yields, none before the first, and an answer of one
/// chunk never yields. Built in one call, all the rows fall in one stretch.
#[tokio::test(flavor = "current_thread")]
async fn at_most_a_chunk_of_chat_rows_is_built_between_two_yields() {
    let (turns, other) = counted_turns();
    let proto = long_proto(LONG);
    // No candidate is asked for: one decode a row, each noted with the other
    // task's turns so far.
    let rows = RefCell::new(Vec::new());
    let decode = |id: u32| {
        rows.borrow_mut().push(turns.load(Ordering::Relaxed));
        format!("t{id}")
    };
    let view = ProtoOutputLogProbs::Vllm(&proto);
    chat_logprobs_in_chunks(view, Some(0), decode).await;
    let rows = rows.into_inner();
    let built: Vec<usize> = rows.chunk_by(|a, b| a == b).map(<[usize]>::len).collect();
    let mut expected = vec![DECODE_CHUNK_TOKENS; 4];
    expected.push(1);
    assert_eq!(built, expected, "the chat rows built between two yields");
    assert_eq!(rows[0], 0, "nothing awaits before the first chunk");

    // An answer of one chunk never yields: no turn of the other task in it.
    let before = turns.load(Ordering::Relaxed);
    let short = long_proto(DECODE_CHUNK_TOKENS as u16);
    let view = ProtoOutputLogProbs::Vllm(&short);
    chat_logprobs_in_chunks(view, Some(0), |id| format!("t{id}")).await;
    assert_eq!(turns.load(Ordering::Relaxed), before);
    other.abort();
}
