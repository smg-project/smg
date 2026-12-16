//! Prompts rendered by segments: the renderer's control tokens are the
//! only control tokens, whatever a message spells.

use std::path::Path;

use serde_json::{json, Value};
use tokenizers::{
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{Merges, Vocab, BPE},
    pre_tokenizers::byte_level::ByteLevel as ByteLevelPreTokenizer,
    AddedToken,
};

use super::super::*;
use crate::chat_template::developer_messages_as_system;

/// The V4.1 control tokens a small vocabulary needs for the renderer's
/// prompts: the special ones and the added ones matched after
/// normalization, as the checkpoint declares them.
const SPECIAL: [&str; 4] = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜ref｜>",
    "<｜/ref｜>",
];
const ADDED: [&str; 7] = [
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
    "<think>",
    "</think>",
    "｜DSML｜",
    "<｜latest_reminder｜>",
];

/// A byte-level BPE over the 256 byte characters (no merges) with the
/// control tokens above, served by the V4.1 renderer.
fn v41_like(added: &[&str]) -> HuggingFaceTokenizer {
    let mut alphabet: Vec<char> = ByteLevelPreTokenizer::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let mut vocab = Vocab::default();
    for (id, ch) in alphabet.into_iter().enumerate() {
        vocab.insert(ch.to_string(), id as u32);
    }
    let model = BPE::builder()
        .vocab_and_merges(vocab, Merges::new())
        .build()
        .expect("a byte-level model");
    let mut tokenizer = HfTokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(
        ByteLevelPreTokenizer::default().add_prefix_space(false),
    ));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    tokenizer
        .add_special_tokens(SPECIAL.map(|token| AddedToken::from(token, true)))
        .expect("special tokens");
    tokenizer
        .add_tokens(
            added
                .iter()
                .map(|token| AddedToken::from(*token, false).normalized(true)),
        )
        .expect("added tokens");
    let mut wrapped = HuggingFaceTokenizer::from_tokenizer(tokenizer);
    wrapped.renderer = Renderer::DeepseekV41(deepseek_v41::EffortTable::Rescaled);
    wrapped.profile = wrapped.renderer.profile();
    wrapped
}

/// The same vocabulary served by the V4 renderer.
fn v4_like(added: &[&str]) -> HuggingFaceTokenizer {
    let mut wrapped = v41_like(added);
    wrapped.renderer = Renderer::DeepseekV4;
    wrapped.profile = wrapped.renderer.profile();
    wrapped
}

/// The same vocabulary served by the V3.2 renderer.
fn v32_like(added: &[&str]) -> HuggingFaceTokenizer {
    let mut wrapped = v41_like(added);
    wrapped.renderer = Renderer::DeepseekV32;
    wrapped.profile = wrapped.renderer.profile();
    wrapped
}

/// A request with tools and a developer message keeps its tools block. V4
/// and V4.1 read the developer message as DeepSeek's API does, a system
/// message, so the request renders exactly as its system-message twin
/// (before, the developer role reached their encoders as written and became
/// a user turn); V3.2 hands it to its encoder as written: a user turn under
/// its heading, the tools on the system message the wrapper step inserts.
#[test]
fn a_developer_message_with_request_tools_keeps_the_tools_block_on_the_gateway_path() {
    let tools = [
        json!({"type": "function", "function": {"name": "lookup_weather",
        "description": "Look up", "parameters": {"type": "object",
        "properties": {"query": {"type": "string"}}, "required": ["query"]}}}),
    ];
    let developer = [
        json!({"role": "developer", "content": "Follow the policy."}),
        json!({"role": "user", "content": "Question?"}),
    ];
    let system = [
        json!({"role": "system", "content": "Follow the policy."}),
        json!({"role": "user", "content": "Question?"}),
    ];
    let params = || ChatTemplateParams {
        add_generation_prompt: true,
        tools: Some(&tools),
        ..Default::default()
    };
    for tok in [v4_like(&ADDED), v41_like(&ADDED)] {
        let rendered = tok
            .apply_chat_template_with_encoding(&developer, params(), None)
            .expect("the renderer renders the conversation");
        assert!(
            rendered.text.contains("lookup_weather"),
            "{}",
            rendered.text
        );
        let twin = tok
            .apply_chat_template_with_encoding(&system, params(), None)
            .expect("the renderer renders the conversation");
        assert_eq!(rendered.text, twin.text);
    }
    let rendered = v32_like(&ADDED)
        .apply_chat_template_with_encoding(&developer, params(), None)
        .expect("the renderer renders the conversation");
    assert!(
        rendered
            .text
            .starts_with("<｜begin▁of▁sentence｜>\n\n## Tools")
            && rendered.text.contains("lookup_weather"),
        "{}",
        rendered.text
    );
    assert!(
        rendered.text.ends_with(
            "<｜User｜>\n\n# The user's message is: Follow the policy.<｜Assistant｜></think>\
             <｜User｜>Question?<｜Assistant｜></think>"
        ),
        "{}",
        rendered.text
    );
}

fn chat_params() -> ChatTemplateParams<'static> {
    ChatTemplateParams {
        add_generation_prompt: true,
        thinking: Some(false),
        ..Default::default()
    }
}

/// The native renderers write the generation header whatever the request
/// asked, as the engines' own encoders do, and report it: a prompt
/// rendered under `add_generation_prompt: false` still ends in the header
/// and the open think block, so the gateway keeps its reasoning parser
/// armed for it.
#[test]
fn the_native_renderers_report_the_header_they_write_whatever_the_request_asked() {
    let messages = [json!({"role": "user", "content": "hi"})];
    for tok in [v41_like(&ADDED), v4_like(&ADDED)] {
        let params = ChatTemplateParams {
            add_generation_prompt: false,
            thinking: Some(true),
            ..Default::default()
        };
        let rendered = tok
            .apply_chat_template_with_encoding(&messages, params, None)
            .expect("the renderer renders the conversation");
        assert!(
            rendered.text.ends_with("<｜Assistant｜><think>"),
            "{}",
            rendered.text
        );
        assert!(rendered.generation_prompt);
        assert!(!rendered.continued_final_message);
    }
}

/// V4.1 continues a trailing assistant message when `continue_final_message`
/// asks (no EOS, no header: the prompt is not rendered for generation);
/// `add_generation_prompt: false` alone is not read, and the message is
/// closed as the renderer's reference closes it, with no header after it.
#[test]
fn v41_continues_the_final_message_only_when_asked() {
    let tok = v41_like(&ADDED);
    let messages = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "Sure,"}),
    ];
    let render = |continue_final_message: bool| {
        let params = ChatTemplateParams {
            add_generation_prompt: false,
            continue_final_message,
            thinking: Some(false),
            ..Default::default()
        };
        tok.apply_chat_template_with_encoding(&messages, params, None)
            .expect("the renderer renders the conversation")
    };
    let continued = render(true);
    assert!(
        continued.text.ends_with("<｜Assistant｜></think>Sure,"),
        "{}",
        continued.text
    );
    assert!(continued.continued_final_message);
    assert!(!continued.generation_prompt);
    let closed = render(false);
    assert!(
        closed
            .text
            .ends_with("<｜Assistant｜></think>Sure,<｜end▁of▁sentence｜>"),
        "{}",
        closed.text
    );
    assert!(!closed.continued_final_message);
    assert!(!closed.generation_prompt);
}

/// The native path reports a continuation only where the renderer
/// continued, and the header only where it wrote one: V4 closes a
/// trailing assistant message with EOS whatever the request asked (no
/// continuation, no header), and V4.1 continues a trailing assistant
/// message only, so a trailing user message takes the header.
#[test]
fn the_native_renderers_report_a_continuation_only_where_they_continue() {
    let params = || ChatTemplateParams {
        add_generation_prompt: false,
        continue_final_message: true,
        thinking: Some(false),
        ..Default::default()
    };
    let assistant_last = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "Sure,"}),
    ];
    let rendered = v4_like(&ADDED)
        .apply_chat_template_with_encoding(&assistant_last, params(), None)
        .expect("the renderer renders the conversation");
    assert!(
        rendered.text.ends_with("Sure,<｜end▁of▁sentence｜>"),
        "{}",
        rendered.text
    );
    assert!(!rendered.continued_final_message);
    assert!(!rendered.generation_prompt);
    let user_last = [json!({"role": "user", "content": "q"})];
    let rendered = v41_like(&ADDED)
        .apply_chat_template_with_encoding(&user_last, params(), None)
        .expect("the renderer renders the conversation");
    assert!(
        rendered.text.ends_with("<｜Assistant｜></think>"),
        "{}",
        rendered.text
    );
    assert!(!rendered.continued_final_message);
    assert!(rendered.generation_prompt);
}

/// V4.1 reports the continuation of the conversation it renders. An empty
/// system message after the final assistant message stays there (dropping
/// it, as DeepSeek's API drops an empty system message elsewhere, would
/// leave the assistant's turn closed with no turn opened), so a request
/// that asks to continue gets a new turn after it, and the report says
/// there is no continuation, as the text reads.
#[test]
fn v41_reports_the_continuation_of_the_conversation_it_renders() {
    let messages = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "assistant", "content": "Sure,"}),
        json!({"role": "system", "content": ""}),
    ];
    let rendered = v41_like(&ADDED)
        .apply_chat_template_with_encoding(
            &messages,
            ChatTemplateParams {
                add_generation_prompt: false,
                continue_final_message: true,
                thinking: Some(false),
                ..Default::default()
            },
            None,
        )
        .expect("the renderer renders the conversation");
    assert!(
        rendered
            .text
            .ends_with("Sure,<｜end▁of▁sentence｜><｜System｜><｜Assistant｜></think>"),
        "{}",
        rendered.text
    );
    assert!(!rendered.continued_final_message);
    assert!(rendered.generation_prompt);
}

/// The report follows the text where the renderers differ on a trailing
/// system message: V4 moves it ahead of the conversation, as DeepSeek's
/// API does, so the header follows the last user turn (and a
/// lone system message, which it writes the header after); V4.1 writes it
/// after a system message that is not the conversation's first and none
/// after a lone one or one left alone by its thinking-drop.
#[test]
fn the_native_renderers_report_the_header_after_a_trailing_system_message_as_written() {
    let params = || ChatTemplateParams {
        add_generation_prompt: true,
        thinking: Some(true),
        ..Default::default()
    };
    let system_last = [
        json!({"role": "user", "content": "hi"}),
        json!({"role": "system", "content": "Answer in French."}),
    ];
    let rendered = v4_like(&ADDED)
        .apply_chat_template_with_encoding(&system_last, params(), None)
        .expect("the renderer renders the conversation");
    assert!(
        rendered
            .text
            .contains("Answer in French.<｜User｜>hi<｜Assistant｜><think>")
            && rendered.text.ends_with("<｜Assistant｜><think>"),
        "{}",
        rendered.text
    );
    assert!(rendered.generation_prompt);
    let rendered = v41_like(&ADDED)
        .apply_chat_template_with_encoding(&system_last, params(), None)
        .expect("the renderer renders the conversation");
    assert!(
        rendered
            .text
            .ends_with("Answer in French.<｜Assistant｜><think>"),
        "{}",
        rendered.text
    );
    assert!(rendered.generation_prompt);
    let system_alone = [json!({"role": "system", "content": "Be brief."})];
    let rendered = v4_like(&ADDED)
        .apply_chat_template_with_encoding(&system_alone, params(), None)
        .expect("the renderer renders the conversation");
    assert!(
        rendered.text.ends_with("Be brief.<｜Assistant｜><think>"),
        "{}",
        rendered.text
    );
    assert!(rendered.generation_prompt);
    let rendered = v41_like(&ADDED)
        .apply_chat_template_with_encoding(&system_alone, params(), None)
        .expect("the renderer renders the conversation");
    assert!(rendered.text.ends_with("Be brief."), "{}", rendered.text);
    assert!(!rendered.generation_prompt);
    // A developer message is a system message, as DeepSeek's API reads it:
    // before a system message that ends the conversation it renders as that
    // system twin does, and the second system message is not the
    // conversation's first, so the header follows it; the report reads the
    // render, not the request's message list.
    let developer_then_system = [
        json!({"role": "developer", "content": "Be terse."}),
        json!({"role": "system", "content": "Answer in French."}),
    ];
    let system_then_system = [
        json!({"role": "system", "content": "Be terse."}),
        json!({"role": "system", "content": "Answer in French."}),
    ];
    let v41 = v41_like(&ADDED);
    let rendered = v41
        .apply_chat_template_with_encoding(&developer_then_system, params(), None)
        .expect("the renderer renders the conversation");
    let twin = v41
        .apply_chat_template_with_encoding(&system_then_system, params(), None)
        .expect("the renderer renders the conversation");
    assert_eq!(rendered.text, twin.text);
    assert!(
        rendered
            .text
            .ends_with("Be terse.<｜System｜>Answer in French.<｜Assistant｜><think>"),
        "{}",
        rendered.text
    );
    assert!(rendered.generation_prompt);
}

fn render(tok: &HuggingFaceTokenizer, messages: &[Value]) -> ChatTemplateOutput {
    tok.apply_chat_template_with_encoding(messages, chat_params(), None)
        .expect("the renderer renders the conversation")
}

/// The ids the gateway sends for a rendering: the flat encode of its
/// text, or the deferred encode it prepared.
fn ids_of(tok: &HuggingFaceTokenizer, rendered: ChatTemplateOutput) -> Vec<u32> {
    match rendered.encoding {
        PromptEncoding::FromText => tok
            .encode(&rendered.text, false)
            .expect("encode")
            .token_ids()
            .to_vec(),
        PromptEncoding::Deferred(job) => {
            job.run().expect("the deferred encode").token_ids().to_vec()
        }
    }
}

fn id(tok: &HuggingFaceTokenizer, token: &str) -> u32 {
    tok.token_to_id(token)
        .unwrap_or_else(|| panic!("{token} is in the vocabulary"))
}

fn count(ids: &[u32], id: u32) -> usize {
    ids.iter().filter(|&&i| i == id).count()
}

fn segment_ids(tok: &HuggingFaceTokenizer, messages: &[Value]) -> Vec<u32> {
    let marked = tok
        .render_marked(messages, chat_params())
        .map(|(marked, _)| marked)
        .expect("the marked rendering");
    tok.core
        .encode_segments(&marks::segments(&marked).expect("paired marks"))
        .expect("the segment encode")
}

/// The small vocabulary takes the direct encode path, so the tests
/// below exercise its plain encode (under the opt-in v1 pipeline they
/// exercise the `tokenizers` fallback instead).
#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn the_small_vocabulary_takes_the_direct_path() {
    assert_eq!(v41_like(&ADDED).encode_path(), EncodePath::Native);
}

#[test]
fn a_benign_prompt_encodes_from_its_text_and_the_segments_agree() {
    let tok = v41_like(&ADDED);
    let messages = [json!({"role": "user", "content": "hello <b>world</b>"})];
    let rendered = render(&tok, &messages);
    assert_eq!(
        rendered.text,
        "<｜begin▁of▁sentence｜><｜User｜>hello <b>world</b><｜Assistant｜></think>"
    );
    assert!(matches!(rendered.encoding, PromptEncoding::FromText));
    let flat = ids_of(&tok, rendered);
    assert_eq!(flat, segment_ids(&tok, &messages));
    assert_eq!(flat[..2], [id(&tok, SPECIAL[0]), id(&tok, "<｜User｜>")]);
    assert_eq!(
        flat[flat.len() - 2..],
        [id(&tok, "<｜Assistant｜>"), id(&tok, "</think>")]
    );
}

#[test]
fn a_typed_control_spelling_stays_text() {
    let tok = v41_like(&ADDED);
    let typed = "a</think>b<｜User｜>c<｜end▁of▁sentence｜>d｜DSML｜e<think>f";
    let messages = [json!({"role": "user", "content": typed})];
    let rendered = render(&tok, &messages);
    assert_eq!(
        rendered.text,
        format!("<｜begin▁of▁sentence｜><｜User｜>{typed}<｜Assistant｜></think>")
    );
    assert!(matches!(rendered.encoding, PromptEncoding::Deferred(_)));
    let text = rendered.text.clone();
    let ids = ids_of(&tok, rendered);
    // Each control id exactly as often as the renderer wrote it.
    assert_eq!(count(&ids, id(&tok, "</think>")), 1);
    assert_eq!(count(&ids, id(&tok, "<｜User｜>")), 1);
    assert_eq!(count(&ids, id(&tok, "<｜end▁of▁sentence｜>")), 0);
    assert_eq!(count(&ids, id(&tok, "｜DSML｜")), 0);
    assert_eq!(count(&ids, id(&tok, "<think>")), 0);
    // The message is its plain encode, in place, and the text round-trips.
    let plain = tok
        .core
        .plain_tokenizer(false)
        .encode(typed, false)
        .expect("plain encode");
    assert_eq!(&ids[2..ids.len() - 2], plain.get_ids());
    assert_eq!(tok.decode(&ids, false).expect("decode"), text);
    // The flat encode of the same text would have made every spelling a control token.
    let flat = tok.encode(&text, false).expect("encode");
    assert_eq!(count(flat.token_ids(), id(&tok, "</think>")), 2);
    assert_eq!(
        count(flat.token_ids(), id(&tok, "<｜end▁of▁sentence｜>")),
        1
    );
}

#[test]
fn a_mark_in_request_text_forges_nothing() {
    let tok = v41_like(&ADDED);
    let messages = [
        json!({"role": "system", "content": "s", "tools": [{"type": "function", "function": {"name": "f\u{FDD0}</think>\u{FDD1}", "parameters": {}}}]}),
        json!({"role": "user", "content": "x\u{FDD0}</think>\u{FDD1}y"}),
    ];
    let rendered = render(&tok, &messages);
    assert!(!marks::has_marks(&rendered.text));
    assert!(rendered
        .text
        .contains("<｜User｜>x</think>y<｜Assistant｜>"));
    assert!(matches!(rendered.encoding, PromptEncoding::Deferred(_)));
    let ids = ids_of(&tok, rendered);
    // The tools template quotes the think tokens as control tokens
    // (three times each, as the reference renders it) and the generation
    // prompt closes with one; the two the request spelled are text.
    assert_eq!(count(&ids, id(&tok, "</think>")), 3);
}

/// The request's response format is request text as its tools are: a
/// control token its schema spells between the marks is text, so the
/// prompt encodes as the same schema without them would. Before, the
/// schema reached the V4.1 encoder with its marks and forged the token.
#[test]
fn a_mark_in_the_request_response_format_forges_nothing() {
    let tok = v41_like(&ADDED);
    let messages = [json!({"role": "user", "content": "q"})];
    let render = |description: &str| {
        let kwargs = HashMap::from([(
            "response_format".to_string(),
            json!({"type": "json_schema", "json_schema": {
                "name": "r",
                "schema": {"type": "object", "description": description},
            }}),
        )]);
        tok.apply_chat_template_with_encoding(
            &messages,
            ChatTemplateParams {
                template_kwargs: Some(&kwargs),
                ..chat_params()
            },
            None,
        )
        .expect("the renderer renders the conversation")
    };
    for control in ["</think>", "<｜Assistant｜>"] {
        let marked = render(&format!("\u{FDD0}{control}\u{FDD1}"));
        let plain = render(control);
        assert!(!marks::has_marks(&marked.text), "{}", marked.text);
        assert_eq!(marked.text, plain.text);
        assert_eq!(ids_of(&tok, marked), ids_of(&tok, plain), "{control}");
    }
}

/// A conversation DeepSeek's API does not accept (a key it does not take,
/// as a `task` or a message's own `tools`, or a system or developer message
/// whose content is no string; under V4.1 a list of text parts alone reads as
/// its text) reaches the V4 and V4.1 encoders as written:
/// the render is the encoder's own render of the list (its refusal where it
/// refuses), the request's tools attached as the engine's wrapper attaches
/// them and its response format left to the decoding constraint, as before
/// the renderers read a request as the API does. The API-shaped twin of the
/// first conversation is read as the API reads it.
#[test]
fn a_conversation_the_api_does_not_accept_renders_as_its_encoder_renders_it() {
    let request_tools = [json!({"type": "function", "function": {
        "name": "ping", "description": "d", "parameters": {}
    }})];
    let kwargs = HashMap::from([(
        "response_format".to_string(),
        json!({"type": "json_object"}),
    )]);
    // Each conversation, and whether V4.1 takes it as written too.
    let conversations = [
        // A task-bearing system message, with the JSON format after it.
        (
            vec![
                json!({"role": "system", "content": "A.", "task": "query"}),
                json!({"role": "developer", "content": "B."}),
                json!({"role": "user", "content": "hi"}),
            ],
            true,
        ),
        (
            vec![
                json!({"role": "user", "content": "hi"}),
                json!({"role": "system", "content": "", "task": "query"}),
            ],
            true,
        ),
        // A message's own tools.
        (
            vec![
                json!({"role": "system", "content": "A.", "tools": request_tools}),
                json!({"role": "user", "content": "hi"}),
                json!({"role": "system", "content": "B."}),
            ],
            true,
        ),
        // A developer message of text and an image.
        (
            vec![
                json!({"role": "developer", "content": [
                    {"type": "text", "text": "Be brief"}, {"type": "image"}
                ]}),
                json!({"role": "user", "content": "hi"}),
            ],
            true,
        ),
        // A developer message of text parts, as a raw caller writes it: V4.1
        // reads them as its text.
        (
            vec![
                json!({"role": "developer", "content": [{"type": "text", "text": "Be brief"}]}),
                json!({"role": "user", "content": "hi"}),
            ],
            false,
        ),
    ];
    let text = |rendered: Result<String>| rendered.map_err(|error| format!("{error:#}"));
    for (messages, through_v41) in &conversations {
        for tools in [None, Some(&request_tools[..])] {
            let params = || ChatTemplateParams {
                add_generation_prompt: true,
                tools,
                template_kwargs: Some(&kwargs),
                ..Default::default()
            };
            let attached = inject_tools_into_messages(messages, tools);
            let listed = attached.as_deref().unwrap_or(messages);
            let v4 = deepseek_v4::render_messages(
                listed,
                deepseek_v32::ThinkingMode::Thinking,
                &deepseek_v4::EncodeParams {
                    add_default_bos_token: true,
                    drop_thinking: resolve_drop_thinking(listed),
                    reasoning_effort: Some(deepseek_v4::ReasoningEffort::High),
                },
            )
            .map(|marked| marks::strip(&marked).into_owned());
            let v41 = deepseek_v41::render_messages(
                messages.clone(),
                tools,
                None,
                deepseek_v32::ThinkingMode::Thinking,
                &deepseek_v41::EncodeParams::default(),
            )
            .map(|marked| marks::strip(&marked).into_owned());
            let renderers = [(v4_like(&ADDED), v4), (v41_like(&ADDED), v41)];
            for (tok, encoder) in renderers.into_iter().take(if *through_v41 { 2 } else { 1 }) {
                let rendered = text(
                    tok.apply_chat_template_with_encoding(messages, params(), None)
                        .map(|rendered| rendered.text),
                );
                match (rendered, encoder) {
                    (Ok(rendered), Ok(encoder)) => {
                        assert_eq!(rendered, encoder, "{messages:?}");
                        assert!(!rendered.contains("Response Format"), "{rendered}");
                    }
                    (Err(rendered), Err(encoder)) => {
                        assert!(rendered.contains(&encoder.to_string()), "{rendered}");
                    }
                    (rendered, encoder) => panic!("{messages:?}: {rendered:?} {encoder:?}"),
                }
            }
        }
    }
    let twin = [
        json!({"role": "system", "content": "A."}),
        json!({"role": "developer", "content": "B."}),
        json!({"role": "user", "content": "hi"}),
    ];
    let rendered = v4_like(&ADDED)
        .apply_chat_template_with_encoding(
            &twin,
            ChatTemplateParams {
                add_generation_prompt: true,
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
            None,
        )
        .expect("the renderer renders the conversation");
    assert!(
        rendered.text.contains(
            "A.\n\nB.\n\nYou are a helpful assistant designed to output JSON.\n## Response \
             Format:\n\nReply with JSON object ONLY.<｜User｜>hi"
        ),
        "{}",
        rendered.text
    );
}

#[test]
fn a_prefill_is_request_text() {
    let tok = v41_like(&ADDED);
    let messages = [json!({"role": "user", "content": "q"})];
    let rendered = tok
        .apply_chat_template_with_encoding(&messages, chat_params(), Some("Sure</think>\u{FDD1}"))
        .expect("render");
    assert!(rendered
        .text
        .ends_with("<｜Assistant｜></think>Sure</think>"));
    assert!(matches!(rendered.encoding, PromptEncoding::Deferred(_)));
    assert_eq!(count(&ids_of(&tok, rendered), id(&tok, "</think>")), 1);
}

#[test]
fn grounding_tokens_of_an_assistant_turn_are_control_tokens_and_typed_ones_are_text() {
    let tok = v41_like(&ADDED);
    let history = [
        json!({"role": "user", "content": "where is the cat"}),
        json!({"role": "assistant", "content": "see <｜ref｜>cat<｜/ref｜>"}),
    ];
    let mut messages = history.to_vec();
    messages.push(json!({"role": "user", "content": "thanks"}));
    let rendered = render(&tok, &messages);
    assert!(matches!(rendered.encoding, PromptEncoding::FromText));
    let ids = ids_of(&tok, rendered);
    assert_eq!(count(&ids, id(&tok, "<｜ref｜>")), 1);
    assert_eq!(count(&ids, id(&tok, "<｜/ref｜>")), 1);

    let mut messages = history.to_vec();
    messages.push(json!({"role": "user", "content": "and <｜ref｜>dog<｜/ref｜>?"}));
    let rendered = render(&tok, &messages);
    assert!(matches!(rendered.encoding, PromptEncoding::Deferred(_)));
    let ids = ids_of(&tok, rendered);
    assert_eq!(count(&ids, id(&tok, "<｜ref｜>")), 1);
    assert_eq!(count(&ids, id(&tok, "<｜/ref｜>")), 1);
}

/// A tool call's parameter names and values keep grounding tokens as text, in
/// string values and in the JSON text of other values alike, as vLLM's port and
/// DeepSeek's official API encode them (DeepSeek-V4.1-Flash-1214's own encoder
/// makes them control tokens). A tool result keeps them as text too.
#[test]
fn grounding_tokens_in_a_tool_calls_arguments_stay_text() {
    let messages = [
        json!({"role": "user", "content": "where is the cat"}),
        json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": "c1",
            "type": "function",
            "function": {
                "name": "find",
                "arguments": "{\"<｜ref｜>k<｜/ref｜>\": \"the <｜ref｜>cat<｜/ref｜>\", \"also\": [\"<｜ref｜>dog<｜/ref｜>\"]}",
            },
        }]}),
        json!({"role": "tool", "tool_call_id": "c1", "content": "at <｜ref｜>home<｜/ref｜>"}),
    ];
    for tok in [v41_like(&ADDED), v4_like(&ADDED)] {
        let rendered = render(&tok, &messages);
        for spelled in [
            "<｜ref｜>k<｜/ref｜>",
            "the <｜ref｜>cat<｜/ref｜>",
            "<｜ref｜>dog<｜/ref｜>",
        ] {
            assert!(
                rendered.text.contains(spelled),
                "{spelled}: {}",
                rendered.text
            );
        }
        assert!(matches!(rendered.encoding, PromptEncoding::Deferred(_)));
        let ids = ids_of(&tok, rendered);
        assert_eq!(count(&ids, id(&tok, "<｜ref｜>")), 0);
        assert_eq!(count(&ids, id(&tok, "<｜/ref｜>")), 0);
    }
}

/// A mark a client escapes in a tool call's JSON arguments (`\ufdd0`) becomes a character
/// only when the renderer parses them, after the request's marks were stripped: it forges
/// nothing, and the arguments render as if the client had sent no mark, a lone one included.
/// V4.1 and V4 parse the arguments in the family's shared `push_arguments_dsml`, V3.2 in
/// its own `encode_arguments_to_dsml`.
#[test]
fn a_mark_escaped_in_tool_call_arguments_forges_no_control_token() {
    let conversation = |arguments: &str| {
        [
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "", "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "find", "arguments": arguments},
            }]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "r"}),
        ]
    };
    for (family, tok) in [
        ("V4.1", v41_like(&ADDED)),
        ("V4", v4_like(&ADDED)),
        ("V3.2", v32_like(&ADDED)),
    ] {
        for spelling in ["<｜User｜>", "<｜ref｜>"] {
            let escaped = render(
                &tok,
                &conversation(&format!("{{\"q\": \"\\ufdd0{spelling}\\ufdd1\"}}")),
            );
            let plain = render(&tok, &conversation(&format!("{{\"q\": \"{spelling}\"}}")));
            assert_eq!(escaped.text, plain.text, "{family} {spelling}");
            assert_eq!(
                ids_of(&tok, escaped),
                ids_of(&tok, plain),
                "{family} {spelling}"
            );
        }
        // A parameter name, and a value that is not a string, lose an escaped mark too.
        let escaped = render(
            &tok,
            &conversation("{\"\\ufdd0<｜User｜>\\ufdd1\": [\"\\ufdd0<｜User｜>\\ufdd1\"]}"),
        );
        let plain = render(&tok, &conversation("{\"<｜User｜>\": [\"<｜User｜>\"]}"));
        assert_eq!(escaped.text, plain.text, "{family} a name and a list");
        assert_eq!(
            ids_of(&tok, escaped),
            ids_of(&tok, plain),
            "{family} a name and a list"
        );
        let lone = render(&tok, &conversation("{\"q\": \"\\ufdd0x\"}"));
        let plain = render(&tok, &conversation("{\"q\": \"x\"}"));
        assert_eq!(lone.text, plain.text, "{family} a lone mark");
        assert_eq!(
            ids_of(&tok, lone),
            ids_of(&tok, plain),
            "{family} a lone mark"
        );
    }
}

#[test]
fn a_control_token_the_vocabulary_lacks_is_text_as_the_flat_encode_made_it() {
    let tok = v41_like(&ADDED[..6]);
    assert!(tok.token_to_id("<｜latest_reminder｜>").is_none());
    let messages = [
        json!({"role": "user", "content": "q"}),
        json!({"role": "latest_reminder", "content": "r"}),
    ];
    let rendered = render(&tok, &messages);
    assert!(rendered.text.contains("<｜latest_reminder｜>r"));
    assert!(matches!(rendered.encoding, PromptEncoding::Deferred(_)));
    let text = rendered.text.clone();
    let flat = tok
        .encode(&text, false)
        .expect("encode")
        .token_ids()
        .to_vec();
    assert_eq!(ids_of(&tok, rendered), flat);
    // The spelling is encoded with the text around it, as one plain
    // region between the controls the vocabulary has (the reminder
    // follows the user turn's assistant header and think token).
    let marked = tok
        .render_marked(&messages, chat_params())
        .map(|(marked, _)| marked)
        .expect("the marked rendering");
    let segments = marks::segments(&marked).expect("paired marks");
    let joined = tok
        .core
        .encode_segments(&segments)
        .expect("the segment encode");
    let plain = |text: &str| {
        tok.core
            .plain_tokenizer(false)
            .encode(text, false)
            .expect("plain encode")
            .get_ids()
            .to_vec()
    };
    let mut by_hand = vec![id(&tok, "<｜begin▁of▁sentence｜>"), id(&tok, "<｜User｜>")];
    by_hand.extend(plain("q"));
    by_hand.extend([id(&tok, "<｜Assistant｜>"), id(&tok, "</think>")]);
    by_hand.extend(plain("<｜latest_reminder｜>r"));
    assert_eq!(&joined[..by_hand.len()], &by_hand[..]);
}

/// A fixture case as `tests/fixtures/deepseek_v41/render_fixtures.json`
/// records it (the fields the render needs).
#[derive(serde::Deserialize)]
struct Case {
    name: String,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    thinking_mode: String,
    reasoning_effort: Option<Value>,
    drop_thinking: bool,
    continue_final_message: bool,
    /// The checkpoint revision whose encoder recorded the text, when it
    /// is not the file's `revision`: the revisions differ in their
    /// effort table.
    encoder_revision: Option<String>,
    text: String,
}

/// The fixture file: the effort tiers of the revision that recorded the
/// cases without an `encoder_revision` of their own, those of the
/// current revision, and the cases.
#[derive(serde::Deserialize)]
struct Fixtures {
    revision: String,
    effort_tiers: HashMap<String, u8>,
    current_revision: String,
    current_effort_tiers: HashMap<String, u8>,
    cases: Vec<Case>,
}

/// The encoder's budget line, as V4.1's chat templates write it.
const EFFORT_LINE: &str =
    "Reasoning Effort: {{ budget }} (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

/// A V4.1 chat template's effort map, as the checkpoint's revisions write
/// it, around the encoder's budget line.
fn effort_template(map: &str) -> String {
    format!(
        "{{%- if reasoning_effort is not defined or reasoning_effort is none -%}}\
         {{%- set reasoning_effort = 'high' -%}}{{%- endif -%}}\
         {{%- set effort_map = {map} -%}}\
         {{%- if reasoning_effort is string -%}}{{%- set budget = effort_map[reasoning_effort] -%}}\
         {{%- else -%}}{{%- set budget = reasoning_effort -%}}{{%- endif -%}}\
         <｜System｜>{EFFORT_LINE}\
         {{%- for m in messages -%}}<｜User｜>{{{{ m.content }}}}{{%- endfor -%}}<｜Assistant｜>"
    )
}

/// The budget the V4.1 renderer writes for `reasoning_effort`.
fn budget_written(tok: &HuggingFaceTokenizer, effort: Value) -> u8 {
    let kwargs = HashMap::from([("reasoning_effort".to_string(), effort)]);
    let params = ChatTemplateParams {
        add_generation_prompt: true,
        template_kwargs: Some(&kwargs),
        ..Default::default()
    };
    let text = tok
        .apply_chat_template_with_encoding(&[json!({"role": "user", "content": "q"})], params, None)
        .expect("the V4.1 renderer renders the conversation")
        .text;
    let after = text
        .split_once("Reasoning Effort: ")
        .expect("a thinking-mode prompt writes the budget")
        .1;
    after[..after.find(' ').expect("the budget ends")]
        .parse()
        .expect("a budget")
}

/// The V4.1 encoder renders every effort name as DeepSeek's API reads it,
/// whatever the active chat template writes: replacing the template with one
/// whose map gives `medium` its own budget (62 as DeepSeek-V4.1-Flash's does,
/// 75 as its 1017 and 1214 releases' do) changes nothing, and `medium` is
/// `high`'s budget under either effort table.
#[test]
fn the_v41_encoder_renders_efforts_without_reading_the_chat_template() {
    let mut tok = v41_like(&ADDED);
    for map in [
        None,
        Some(r#"{"low": 50, "medium": 62, "high": 75, "max": 100}"#),
        Some(r#"{"low": 50, "medium": 75, "high": 75, "max": 100}"#),
        Some(r#"{"low": 50, "medium": 9, "high": 75}"#),
    ] {
        if let Some(map) = map {
            tok.set_chat_template(effort_template(map)).unwrap();
        }
        for (table, low, high) in [
            (deepseek_v41::EffortTable::Rescaled, 50, 75),
            (deepseek_v41::EffortTable::Original, 25, 50),
        ] {
            tok.renderer = Renderer::DeepseekV41(table);
            assert_eq!(
                budget_written(&tok, json!("medium")),
                high,
                "{map:?} {table:?}"
            );
            assert_eq!(
                budget_written(&tok, json!("minimal")),
                low,
                "{map:?} {table:?}"
            );
            assert_eq!(budget_written(&tok, json!("low")), low, "{map:?} {table:?}");
        }
    }
}

/// The effort table a recorded tier map is, by the rule
/// [`deepseek_v41::EffortTable::detect_from_encoder_source`] applies to
/// the encoder source: `low` at 25 is the first published table.
fn effort_table_of(tiers: &HashMap<String, u8>) -> deepseek_v41::EffortTable {
    if tiers.get("low") == Some(&25) {
        deepseek_v41::EffortTable::Original
    } else {
        deepseek_v41::EffortTable::Rescaled
    }
}

#[derive(serde::Deserialize)]
struct IdCase {
    name: String,
    ids: Vec<u32>,
}

/// With the checkpoint's own vocabulary (the cache the integration tests
/// fill): every recorded prompt is encoded as text (the flat encode cuts
/// out exactly the renderer's control tokens) and its segment encode is
/// the recorded ids; the probe spellings typed in a message stay text.
#[test]
#[expect(
    clippy::print_stderr,
    reason = "the skip notice is test diagnostic output"
)]
fn the_recorded_prompts_of_the_real_vocabulary_encode_the_same_by_segments() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".tokenizer_cache/deepseek_v41");
    let Some(path) = dir.join("tokenizer.json").to_str().map(str::to_owned) else {
        return;
    };
    let Ok(mut tok) = HuggingFaceTokenizer::from_file(&path) else {
        eprintln!(
            "skipping: no DeepSeek-V4.1 tokenizer under {}",
            dir.display()
        );
        return;
    };
    assert!(matches!(tok.renderer, Renderer::DeepseekV41(_)));
    let fixtures: Fixtures = serde_json::from_str(include_str!(
        "../../../tests/fixtures/deepseek_v41/render_fixtures.json"
    ))
    .expect("the fixture shape");
    let cases = &fixtures.cases;
    let ids: Vec<IdCase> = serde_json::from_value(
        serde_json::from_str::<Value>(include_str!(
            "../../../tests/fixtures/deepseek_v41/render_ids_fixtures.json"
        ))
        .expect("id fixtures")["cases"]
            .clone(),
    )
    .expect("the IdCase shape");
    assert_eq!(cases.len(), ids.len());
    let mut controls_seen = 0;
    for (case, expected) in cases.iter().zip(&ids) {
        assert_eq!(case.name, expected.name);
        let mut kwargs = HashMap::from([
            (
                "thinking".to_string(),
                json!(case.thinking_mode == "thinking"),
            ),
            ("drop_thinking".to_string(), json!(case.drop_thinking)),
        ]);
        if let Some(effort) = &case.reasoning_effort {
            kwargs.insert("reasoning_effort".to_string(), effort.clone());
        }
        let params = ChatTemplateParams {
            add_generation_prompt: !case.continue_final_message,
            continue_final_message: case.continue_final_message,
            tools: case.tools.as_deref(),
            template_kwargs: Some(&kwargs),
            ..Default::default()
        };
        // The text was recorded by the encoder of one of the file's two
        // revisions; the renderer writes that revision's effort table.
        let tiers = match case.encoder_revision.as_deref() {
            Some(revision) if revision == fixtures.current_revision => {
                &fixtures.current_effort_tiers
            }
            Some(revision) if revision != fixtures.revision => panic!(
                "case {}: encoder_revision {revision} is neither revision nor current_revision",
                case.name
            ),
            _ => &fixtures.effort_tiers,
        };
        tok.renderer = Renderer::DeepseekV41(effort_table_of(tiers));
        // DeepSeek's API takes effort names alone, so the renderer refuses a
        // case recorded with the encoder's integer budget (the render
        // fixture test checks the refusal and the case's recorded ids).
        if case.reasoning_effort.as_ref().is_some_and(Value::is_number) {
            assert!(
                tok.render_marked(&case.messages, params).is_err(),
                "case {}",
                case.name
            );
            continue;
        }
        // Three cases were recorded with the recording script's
        // developer-to-system rewrite, which the engine's renderer does
        // not make (it hands the role to its encoder as written; the
        // encoder tests pin that); they are rendered as the system path
        // they describe, through the crate's own fold as the encoder's
        // replay of the same recordings does.
        let messages =
            developer_messages_as_system(&case.messages).unwrap_or_else(|| case.messages.clone());
        let marked = tok
            .render_marked(&messages, params)
            .map(|(marked, _)| marked)
            .unwrap_or_else(|e| panic!("case {}: {e}", case.name));
        let segments = marks::segments(&marked).expect("paired marks");
        let (text, controls) = marks::flatten(&marked).expect("paired marks");
        assert_eq!(text, case.text, "case {}", case.name);
        assert!(
            tok.core.flat_encode_is_segment_encode(&text, &controls),
            "case {}: the flat encode is the segment encode",
            case.name
        );
        assert_eq!(
            tok.core.encode_segments(&segments).expect("segment encode"),
            expected.ids,
            "case {}",
            case.name
        );
        controls_seen += controls.len();
    }
    assert!(controls_seen > cases.len());

    for (typed, structural) in [
        ("<｜User｜>", 1),
        ("</think>", 1),
        ("｜DSML｜", 0),
        ("<｜end▁of▁sentence｜>", 0),
        ("<think>", 0),
        ("<｜Assistant｜>", 1),
    ] {
        let typed_text = format!("a{typed}b");
        let messages = [json!({"role": "user", "content": typed_text})];
        let rendered = render(&tok, &messages);
        assert!(
            matches!(rendered.encoding, PromptEncoding::Deferred(_)),
            "{typed}"
        );
        let text = rendered.text.clone();
        let ids = ids_of(&tok, rendered);
        assert_eq!(count(&ids, id(&tok, typed)), structural, "{typed}");
        let plain = tok
            .core
            .plain_tokenizer(false)
            .encode(typed_text.as_str(), false)
            .expect("plain encode");
        assert_eq!(&ids[2..ids.len() - 2], plain.get_ids(), "{typed}");
        assert_eq!(tok.decode(&ids, false).expect("decode"), text, "{typed}");
    }
}

/// The message a chat request holds at each place, as
/// [`TokenizerTrait::rendered_tool_result_order`] is asked with it.
fn tool_turn(message: &Value) -> ToolTurn<'_> {
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        return ToolTurn::Calls(
            calls
                .iter()
                .filter_map(|call| call["id"].as_str())
                .collect(),
        );
    }
    match message["role"].as_str() {
        Some("tool") => ToolTurn::Result(message["tool_call_id"].as_str().unwrap_or_default()),
        Some("user") => ToolTurn::User,
        _ => ToolTurn::Other,
    }
}

#[test]
fn the_deepseek_renderers_name_the_order_their_prompts_hold_tool_results_in() {
    let shot = |place: usize| {
        json!([
            {"type": "image_url", "image_url": {"url": format!("https://example.com/{place}.png")}},
            {"type": "text", "text": format!("about-{place};")}
        ])
    };
    let note = |place: usize| json!(format!("about-{place};"));
    let calls = |ids: &[&str]| {
        let calls: Vec<Value> = ids
            .iter()
            .map(|id| json!({"id": id, "type": "function", "function": {"name": "shot", "arguments": "{}"}}))
            .collect();
        json!({"role": "assistant", "content": "", "tool_calls": calls})
    };
    let result =
        |id: &str, content: Value| json!({"role": "tool", "tool_call_id": id, "content": content});
    let ask = json!({"role": "user", "content": "take the screenshots"});
    let marked = format!("x{}", marks::START);
    let v41 = v41_like(&ADDED);
    let v4 = v4_like(&ADDED);
    let rows: [(&str, &HuggingFaceTokenizer, Vec<Value>); 9] = [
        (
            "a user message inside a run, an unknown id, two runs",
            &v41,
            vec![
                ask.clone(),
                calls(&["a", "b", "c"]),
                result("c", shot(2)),
                json!({"role": "user", "content": shot(3)}),
                result("b", shot(4)),
                result("unknown", shot(5)),
                calls(&["d", "e"]),
                result("e", shot(7)),
                result("d", shot(8)),
            ],
        ),
        (
            "an assistant message without calls keeps the ranks of the list before it",
            &v41,
            vec![
                ask.clone(),
                calls(&["a", "b"]),
                result("b", shot(2)),
                result("a", shot(3)),
                json!({"role": "assistant", "content": "and again"}),
                result("b", shot(5)),
                result("a", shot(6)),
            ],
        ),
        (
            "an empty list clears the ranks",
            &v41,
            vec![
                ask.clone(),
                calls(&["a", "b"]),
                result("b", shot(2)),
                result("a", shot(3)),
                calls(&[]),
                result("b", shot(5)),
                result("a", shot(6)),
            ],
        ),
        (
            "a system message splits a run",
            &v41,
            vec![
                ask.clone(),
                calls(&["a", "b", "c", "d"]),
                result("d", shot(2)),
                result("c", shot(3)),
                json!({"role": "system", "content": "go on"}),
                result("b", shot(5)),
                result("a", shot(6)),
            ],
        ),
        (
            "a developer message splits a run",
            &v41,
            vec![
                ask.clone(),
                calls(&["a", "b", "c", "d"]),
                result("d", shot(2)),
                result("c", shot(3)),
                json!({"role": "developer", "content": "go on"}),
                result("b", shot(5)),
                result("a", shot(6)),
            ],
        ),
        (
            "an id repeated in a list takes its last rank",
            &v41,
            vec![
                ask.clone(),
                calls(&["a", "b", "a"]),
                result("a", shot(2)),
                result("b", shot(3)),
            ],
        ),
        (
            "ids are compared without the renderer's marks",
            &v41,
            vec![
                ask.clone(),
                calls(&["x", &marked]),
                result(&marked, shot(2)),
                result("x", shot(3)),
            ],
        ),
        (
            "one tool result",
            &v41,
            vec![ask.clone(), calls(&["a", "b"]), result("b", shot(2))],
        ),
        (
            "text results under V4",
            &v4,
            vec![
                ask.clone(),
                calls(&["a", "b", "c"]),
                result("c", note(2)),
                result("a", note(3)),
                result("b", note(4)),
            ],
        ),
    ];
    for (row, tok, messages) in rows {
        let params = ChatTemplateParams {
            add_generation_prompt: true,
            thinking: Some(false),
            ..Default::default()
        };
        let prompt = tok
            .apply_chat_template_with_encoding(&messages, params, None)
            .expect("the renderer renders the conversation")
            .text;
        let in_prompt: Vec<usize> = prompt
            .split("about-")
            .skip(1)
            .filter_map(|behind| behind.split(';').next()?.parse().ok())
            .collect();
        let turns: Vec<ToolTurn<'_>> = messages.iter().map(tool_turn).collect();
        let order = tok.rendered_tool_result_order(&turns);
        let request_order: Vec<usize> = (0..messages.len()).collect();
        let named: Vec<usize> = order
            .clone()
            .unwrap_or(request_order)
            .into_iter()
            .filter(|&place| messages[place]["content"].to_string().contains("about-"))
            .collect();
        assert_eq!(named, in_prompt, "{row}");
        let moved = in_prompt.windows(2).any(|pair| pair[0] > pair[1]);
        assert_eq!(order.is_some(), moved, "{row}");
    }
}
