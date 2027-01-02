use super::*;

fn with_stops(stop_token_ids: Vec<u32>) -> vllm::GenerateRequest {
    vllm::GenerateRequest {
        sampling_params: Some(vllm::SamplingParams {
            stop_token_ids,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn stops_of(req: &vllm::GenerateRequest) -> &[u32] {
    &req.sampling_params.as_ref().unwrap().stop_token_ids
}

#[test]
fn unsampleable_derived_stop_ids_are_dropped() {
    let mut req = with_stops(vec![5, 2000, 7, 1500]);
    drop_unsampleable_derived_stops(&mut req, 2, 1000);
    assert_eq!(stops_of(&req), [5, 2000, 7]);

    let mut req = with_stops(vec![5, 1500]);
    drop_unsampleable_derived_stops(&mut req, 0, 0);
    assert_eq!(stops_of(&req), [5, 1500]);

    // Linear in the list: a long caller list of out-of-vocab ids is kept
    // whole (for the client to refuse) without a scan per id.
    let callers: Vec<u32> = (1000..201_000).collect();
    let mut req = with_stops(callers.iter().copied().chain([1500, 3]).collect());
    drop_unsampleable_derived_stops(&mut req, callers.len(), 1000);
    assert_eq!(stops_of(&req).len(), callers.len() + 1);
    assert_eq!(stops_of(&req).last(), Some(&3));
}

#[test]
fn queued_prompt_tokens_bounds_pd_decode_to_local_tail() {
    use engine_zmq_adapter::{allows_remote_prefill, consumes_remote_prefill};

    let req = |n: u32, kv_json: Option<&str>, prompt_logprobs: Option<i32>| vllm::GenerateRequest {
        kv_transfer_params_json: kv_json.map(str::to_string),
        sampling_params: Some(vllm::SamplingParams {
            n,
            prompt_logprobs,
            ..Default::default()
        }),
        ..Default::default()
    };
    let model = |connector: &str, role: &str, tail: u32| super::super::VllmModelInfo {
        kv_connector: connector.to_string(),
        kv_role: role.to_string(),
        pd_local_tail: tail,
        ..Default::default()
    };
    let queued = |r: &vllm::GenerateRequest, prompt: u32, m: &super::super::VllmModelInfo| {
        let has_flag = kv_transfer_rejection_params(r).is_some();
        assert_eq!(
            has_flag && allows_remote_prefill(r),
            consumes_remote_prefill(r)
        );
        queued_tokens(r, has_flag, prompt, m)
    };
    const DECODE: Option<&str> = Some(r#"{"do_remote_prefill":true}"#);
    const PREFILL: Option<&str> = Some(r#"{"do_remote_decode":true,"do_remote_prefill":false}"#);

    let nixl = |tail| model("NixlConnector", "kv_consumer", tail);
    assert_eq!(
        queued(&req(1, None, None), 32_000, &nixl(1)),
        QueuedTokens::Prompt(32_000)
    );
    assert_eq!(
        queued(&req(1, PREFILL, None), 32_000, &nixl(1)),
        QueuedTokens::Prompt(32_000)
    );
    assert_eq!(
        queued(&req(1, DECODE, None), 32_000, &nixl(0)),
        QueuedTokens::Uncached(1)
    );
    assert_eq!(
        queued(&req(1, DECODE, None), 32_000, &nixl(1)),
        QueuedTokens::Uncached(1)
    );
    assert_eq!(
        queued(&req(1, DECODE, None), 32_000, &nixl(3)),
        QueuedTokens::Uncached(3)
    );
    assert_eq!(
        queued(&req(1, DECODE, None), 2, &nixl(3)),
        QueuedTokens::Uncached(2)
    );
    assert_eq!(
        queued(&req(1, DECODE, None), 0, &nixl(3)),
        QueuedTokens::Uncached(0)
    );
    assert_eq!(
        queued(&req(1, DECODE, Some(0)), 32_000, &nixl(1)),
        QueuedTokens::Prompt(32_000)
    );
    assert_eq!(
        queued(&req(3, DECODE, None), 32_000, &nixl(1)),
        QueuedTokens::Prompt(32_000)
    );
    assert_eq!(
        queued(&req(1, DECODE, None), 32_000, &model("", "", 0)),
        QueuedTokens::Prompt(32_000)
    );
    assert_eq!(
        queued(
            &req(1, DECODE, None),
            32_000,
            &model("NixlConnector", "kv_producer", 1)
        ),
        QueuedTokens::Prompt(32_000)
    );
    assert_eq!(
        queued(
            &req(1, DECODE, None),
            32_000,
            &model("MultiConnector", "kv_consumer", 0)
        ),
        QueuedTokens::Uncached(1)
    );
    assert_eq!(
        queued(
            &req(1, DECODE, None),
            32_000,
            &model("MultiConnector", "kv_consumer", 3)
        ),
        QueuedTokens::Uncached(3)
    );
}
