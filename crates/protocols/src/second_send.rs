use serde::Serialize;
use serde_json::Value;

use crate::common::SecondSend;

/// What is plain in the JSON that is sent, as `place: fields;`. An object is where a row of its
/// place names each of its fields; a `type` that stands first must be there. A field alone holds a
/// scalar or a list of them, `name=place` what is plain there, `name=any` anything, `name=off`
/// false, `name=held` an image as a `data:` URL, `name=|a|b` one of the words. Agents send
/// `metadata`, `edits` and `safeguard` each time.
const PLAIN: &str = "
    message: role name content=content refusal reasoning_content tool_calls=call tool_call_id;
    content: type=|text text cache_control=cache; content: type=|thinking thinking signature;
    content: type=|tool_use id name input=any cache_control=cache; cache: type=|ephemeral;
    content: type=|image_url image_url=picture; picture: url=held detail max_long_side_pixel;
    content: type=|image source=source cache_control=cache;
    source: type=|base64 media_type=|image/png|image/jpeg|image/gif|image/webp data;
    source: type=|url url=held;
    content: type=|tool_result tool_use_id content=content is_error cache_control=cache;
    call: type=|function id function=called; called: name arguments; metadata: user_id;
    tool: type=|function function=function; function: name description parameters=any strict;
    tool: name description input_schema=any strict eager_input_streaming cache_control=cache
        type=|custom; choice: type=|function function=chosen; chosen: name;
    choice: type=|auto|any|tool|none name disable_parallel_tool_use; format: type=|text|json_object;
    format: type=|json_schema json_schema=schema; schema: name description strict schema=any;
    usage: include_usage continuous_usage_stats include_obfuscation; config: effort format=output;
    mode: budget_tokens display effort keep clear_thinking
        type=|enabled|disabled|adaptive|between_tools;
    template: enable_thinking thinking thinking_effort reasoning_effort; edits: edits=edit;
    output: type=|json_schema schema=any; edit: type=|clear_thinking_20251015 keep;
    safeguard: type=|dangerous_tool_use classifier_context=classifier; classifier: v;
    sampling: max_new_tokens temperature top_p top_k min_p n stop stop_token_ids ignore_eos
        skip_special_tokens frequency_penalty presence_penalty repetition_penalty;
    request: model messages=message system=content prompt text input_ids stream stream_options=usage
        tools=tool tool_choice=|auto|none|required tool_choice=choice parallel_tool_calls n echo
        suffix max_tokens max_completion_tokens min_tokens stop stop_sequences stop_token_ids
        ignore_eos skip_special_tokens temperature top_p top_k min_p seed frequency_penalty
        presence_penalty repetition_penalty sampling_params=sampling response_format=format
        output_config=config logprobs top_logprobs return_logprob top_logprobs_num
        return_text_in_logprobs return_bytes return_entropy log_metrics no_logs background=off
        thinking=mode reasoning_effort chat_template_kwargs=template user rid metadata=metadata
        priority prompt_cache_key cache_salt extra_key context_management=edits safeguards=safeguard";

fn names(own: &str, (name, value): (&String, &Value)) -> bool {
    let (own, place) = own.split_once('=').unwrap_or((own, ""));
    value.is_null() || (own == name && (place == "any" || plain(place, value)))
}

fn is_data_image_url(url: &str) -> bool {
    const PREFIX: &[u8] = b"data:image";
    url.as_bytes()
        .get(..PREFIX.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(PREFIX))
}

fn plain(place: &str, value: &Value) -> bool {
    match value {
        _ if place == "off" => *value == false,
        // The server decodes it; any other URL it would fetch once more.
        _ if place == "held" => value.as_str().is_some_and(is_data_image_url),
        _ if place.contains('|') => place.split('|').skip(1).any(|own| *value == own),
        Value::Array(items) => items.iter().all(|item| plain(place, item)),
        Value::Object(fields) => PLAIN.split(';').any(|row| {
            let row = row.trim_start().strip_prefix(place).unwrap_or_default();
            let typed = value["type"].is_string() || !row.starts_with(": type=");
            let known = |field| row.split_whitespace().skip(1).any(|own| names(own, field));
            row.starts_with(": ") && typed && fields.iter().all(known)
        }),
        _ => matches!(place, "" | "content"),
    }
}

pub(crate) fn judged(request: &impl Serialize) -> SecondSend {
    match serde_json::to_value(request) {
        Ok(body) if plain("request", &body) => SecondSend::Harmless,
        _ => SecondSend::Unjudged,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn data_image_held_url_is_ascii_case_insensitive() {
        for url in [
            "data:image/png;base64,AA==",
            "DATA:IMAGE/png;base64,AA==",
            "Data:Image/jpeg;base64,AA==",
            "DATA:image/gif;base64,AA==",
            "data:IMAGE/webp;base64,AA==",
            "DATA:IMAGE",
        ] {
            assert!(plain("held", &json!(url)), "expected held for {url:?}");
            let chat_req = json!({
                "model": "m",
                "messages": [{
                    "role": "user",
                    "content": [{ "type": "image_url", "image_url": { "url": url } }]
                }]
            });
            assert_eq!(judged(&chat_req), SecondSend::Harmless, "chat {url:?}");
            let messages_req = json!({
                "model": "m",
                "messages": [{
                    "role": "user",
                    "content": [{ "type": "image", "source": { "type": "url", "url": url } }]
                }]
            });
            assert_eq!(
                judged(&messages_req),
                SecondSend::Harmless,
                "messages {url:?}"
            );
        }
    }

    #[test]
    fn non_data_image_short_and_utf8_urls_stay_unjudged() {
        for url in [
            "",
            "data",
            "data:",
            "DATA:imag",
            "data:imag\u{e9}",
            "dat\u{e9}:image/png;base64,AA==",
            "\u{1F600}\u{1F600}\u{1F600}",
            "https://example.com/a.png",
            "HTTP://example.com/a.png",
            "data:text/plain,hi",
            "DATA:TEXT/PLAIN,hi",
            "data:application/pdf;base64,AA==",
        ] {
            assert!(!plain("held", &json!(url)), "expected rejected for {url:?}");
            let chat_req = json!({
                "model": "m",
                "messages": [{
                    "role": "user",
                    "content": [{ "type": "image_url", "image_url": { "url": url } }]
                }]
            });
            assert_eq!(judged(&chat_req), SecondSend::Unjudged, "{url:?}");
        }
        assert!(!plain("held", &json!(123)));
        assert!(!plain("held", &json!(true)));
    }
}
