use serde::Serialize;
use serde_json::Value;

use crate::common::SecondSend;

/// What is plain, as `place: fields`: an object is where one row of its place names each of its
/// fields. A field alone holds a scalar or a list of them, `name=place` what is plain in that
/// place, `name=any` anything, and `name="word"` or `name=false` that value. `*` is any name.
const PLAIN: [&str; 18] = [
    "request: model messages=message system=content prompt text input_ids tools=tool n best_of \
     tool_choice=choice parallel_tool_calls echo suffix stream stream_options=usage max_tokens \
     max_completion_tokens max_new_tokens min_tokens min_new_tokens stop stop_sequences ignore_eos \
     stop_token_ids temperature top_p top_k min_p seed sampling_seed logit_bias=map regex ebnf \
     frequency_penalty presence_penalty repetition_penalty sampling_params=request json_schema \
     response_format=output output_format=output output_config=output logprobs top_logprobs \
     return_logprob logprob_start_len top_logprobs_num return_text_in_logprobs return_bytes \
     return_entropy log_metrics no_logs background=false skip_special_tokens thinking=thinking rid \
     chat_template_kwargs=map reasoning_effort verbosity user metadata=metadata service_tier \
     priority prompt_cache_key cache_salt extra_key context_management=edits safeguards=safeguard",
    "usage: include_usage continuous_usage_stats include_obfuscation",
    "message: role name content=content refusal reasoning_content tool_calls=tool tool_call_id",
    r#"content: type="text" text cache_control=cache"#,
    r#"content: type="thinking" thinking signature"#,
    r#"content: type="tool_use" id name input=any cache_control=cache"#,
    r#"content: type="tool_result" tool_use_id content=content is_error cache_control=cache"#,
    r#"tool: type="function" id function=function"#,
    "function: name description parameters=any strict arguments",
    r#"tool: type="custom" name description input_schema=any strict eager_input_streaming cache_control=cache"#,
    "choice: type name function=function disable_parallel_tool_use",
    "output: type effort format=output json_schema=output name description schema=any strict",
    "thinking: type budget_tokens display effort keep clear_thinking",
    "map: *",
    "cache: type",
    // What a coding agent sends with each Messages request.
    "metadata: user_id",
    r#"edits: edits=edits type="clear_thinking_20251015" keep"#,
    r#"safeguard: type="dangerous_tool_use" classifier_context=map"#,
];

fn names(own: &str, (name, value): (&String, &Value)) -> bool {
    let (own, place) = own.split_once('=').unwrap_or((own, ""));
    value.is_null() || ((own == name || own == "*") && (place == "any" || plain(place, value)))
}

fn plain(place: &str, value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().all(|item| plain(place, item)),
        Value::Object(fields) => PLAIN.iter().any(|row| {
            let row = row.strip_prefix(place).unwrap_or_default();
            let known = |field| row.split(' ').skip(1).any(|own| names(own, field));
            row.starts_with(": ") && fields.iter().all(known)
        }),
        _ => matches!(place, "" | "content" | "choice") || format!("{value}") == place,
    }
}

/// Reads the request as it is sent: what is on no list is not harmless.
pub(crate) fn judged(request: &impl Serialize) -> SecondSend {
    match serde_json::to_value(request) {
        Ok(body) if plain("request", &body) => SecondSend::Harmless,
        _ => SecondSend::Unjudged,
    }
}
