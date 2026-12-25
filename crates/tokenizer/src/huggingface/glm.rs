//! Checkpoint-specific GLM rendering and media behavior. A GLM MoE DSA
//! checkpoint (`model_type`
//! `glm_moe_dsa` with the `GlmMoeDsaForCausalLM` architecture, which the
//! text-only GLM-5.2 and GLM-5.3 releases carry) opts out of media processing
//! while its active template renders every media part as the official
//! `<reminder>` text; serving aliases, vision labels and the vision
//! checkpoints (`glm5_next`, `glm4v_moe`) do not.

use std::path::Path;

use crate::{
    chat_template::{
        render_instant, ChatTemplateContentFormat, ChatTemplateParams, ChatTemplateState,
    },
    encoders::glm53,
    native::AddedTokens,
    traits::{MediaHandling, SpecialTokens},
};

/// Presence identifies the GLM text or vision checkpoint family. Media reminders
/// additionally require the active template to render them: the family's own
/// templates do, a replacement template may not.
pub(super) enum Checkpoint {
    Text,
    Flash,
}

impl Checkpoint {
    /// Recognize the checkpoint family from both model type and architecture.
    pub(super) fn load(dir: &Path) -> Option<Self> {
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
        let architectures = config.get("architectures")?.as_array()?;
        let has = |name| architectures.iter().any(|arch| arch.as_str() == Some(name));
        match config.get("model_type")?.as_str()? {
            "glm_moe_dsa" if has("GlmMoeDsaForCausalLM") => Some(Self::Text),
            "glm5_next" if has("Glm5NextForConditionalGeneration") => Some(Self::Flash),
            _ => None,
        }
    }

    /// Both identity and the active template must match: earlier GLM releases
    /// share the text architecture, and overrides may have different behavior.
    pub(super) fn renderer(&self, source: Option<&str>) -> Option<glm53::Template> {
        let template = glm53::Template::detect(source?)?;
        match (self, template) {
            (Self::Text, glm53::Template::Text) | (Self::Flash, glm53::Template::Flash) => {
                Some(template)
            }
            _ => None,
        }
    }

    /// Marks control spellings written by the official GLM Flash template so
    /// literal markers in request text encode as plain text tokens.
    pub(super) fn mark_outputs<'a>(
        checkpoint: Option<&Self>,
        added: impl FnOnce() -> Option<&'a AddedTokens>,
        template: &mut ChatTemplateState,
        special_tokens: &SpecialTokens,
    ) -> anyhow::Result<Option<Vec<String>>> {
        if !matches!(checkpoint, Some(Self::Flash)) {
            return Ok(None);
        }
        added()
            .map(|added| template.mark_glm_flash_outputs(added, special_tokens))
            .transpose()
            .map(Option::flatten)
    }

    /// Opt out of preprocessing only when the active template preserves
    /// reminders: the one a request without tools renders through and the
    /// one a request that declares tools does (a named `tool_use` template),
    /// since the gateway decides media handling once for both. The probes
    /// render with the tokenizer's `special_tokens`, as a request does.
    pub(super) fn media_handling(
        &self,
        template: &ChatTemplateState,
        special_tokens: &SpecialTokens,
    ) -> MediaHandling {
        if matches!(self, Self::Text)
            && [false, true].into_iter().all(|has_tools| {
                template.content_format_for_tools(has_tools) == ChatTemplateContentFormat::OpenAI
            })
            && renders_media_reminders(template, special_tokens)
        {
            MediaHandling::TemplateText
        } else {
            MediaHandling::Preprocess
        }
    }
}

/// Compare actual renders with the official text substitution. No template
/// source matching and no probes on the request path. Reject media anchors,
/// dropped media, or lost surrounding text, even within the same model family.
///
/// The probes carry the part kinds a template is handed: the gateway rewrites
/// a request's media parts (`image_url`, `video_url`, `audio_url`,
/// `input_audio`) to the bare `image`, `video` and `audio` kinds before it
/// renders, so how a template treats the request spellings never decides.
/// They render without tools, with an empty tools list and with one tool:
/// a declared list selects the template a request with tools renders
/// through, and only a nonempty one reaches a template's branch for them.
/// A tool result is probed both answering an assistant's call by its id and
/// answering none in the history, which the family's templates also render.
fn renders_media_reminders(template: &ChatTemplateState, special_tokens: &SpecialTokens) -> bool {
    let one_tool = [serde_json::json!({"type": "function", "function": {
        "name": "probe", "description": "A probe.",
        "parameters": {"type": "object", "properties": {"probe": {"type": "string"}}}
    }})];
    // A tool message answers the assistant's call, whose arguments reach the
    // template as the gateway hands them over (as text, or parsed).
    let arguments = serde_json::json!({"probe": "probe"});
    let arguments = if template.raw_tool_call_arguments() {
        serde_json::Value::String(arguments.to_string())
    } else {
        arguments
    };
    // A call without content reaches the template as no parts, as the
    // gateway hands over an assistant message with no body.
    let call = serde_json::json!({"role": "assistant", "content": [], "tool_calls": [{
        "id": "call_0", "type": "function",
        "function": {"name": "probe", "arguments": arguments},
    }]});
    // One instant for every render: a template that writes the time
    // (`strftime_now`) must not tell two renders apart by the clock alone.
    let now = render_instant();
    for tools in [None, Some(&[][..]), Some(&one_tool[..])] {
        let params = || ChatTemplateParams {
            tools,
            special_tokens: Some(special_tokens),
            now: Some(now),
            ..Default::default()
        };
        for modality in ["image", "video", "audio"] {
            let visible_text = format!(
                "before<reminder>You are unable to process this {modality} because you don't \
                 have multi-modal input ability. Try different methods.</reminder>after"
            );
            // A user turn; a tool result that answers the call; and one that
            // answers no call in the history, which a template may refuse
            // outright (no request renders it then) but must not render
            // without its media.
            let conversations = |content: serde_json::Value| {
                let result = serde_json::json!({
                    "role": "tool", "tool_call_id": "call_0", "content": content
                });
                [
                    (
                        vec![serde_json::json!({"role": "user", "content": content})],
                        true,
                    ),
                    (vec![call.clone(), result.clone()], true),
                    (vec![result], false),
                ]
            };
            let media = conversations(serde_json::json!([
                {"type": "text", "text": "before"}, {"type": modality},
                {"type": "text", "text": "after"}
            ]));
            let text = conversations(serde_json::json!([
                {"type": "text", "text": visible_text}
            ]));
            for ((media, required), (text, _)) in media.into_iter().zip(text) {
                match (
                    template.apply(&media, params()),
                    template.apply(&text, params()),
                ) {
                    (Ok(actual), Ok(expected))
                        if actual == expected && actual.contains(&visible_text) => {}
                    (Err(_), Err(_)) if !required => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{traits::Tokenizer, CacheConfig, CachedTokenizer, HuggingFaceTokenizer};

    const TEMPLATE: &str = include_str!("../../tests/fixtures/glm53/chat_template.jinja");
    const FLASH: &str = glm53::FLASH_TEMPLATE;

    /// Load a minimal tokenizer with checkpoint metadata and the reference template.
    fn tokenizer(config: serde_json::Value) -> HuggingFaceTokenizer {
        tokenizer_with_template(config, TEMPLATE)
    }

    fn tokenizer_with_template(config: serde_json::Value, source: &str) -> HuggingFaceTokenizer {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#).unwrap();
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), source).unwrap();
        HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
    }

    fn glm_flash_tokenizer_json(extra_added: &[serde_json::Value]) -> serde_json::Value {
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), serde_json::json!(0));
        let mut next_id = 1u32;
        for ch in (' '..='~').chain(['\n']) {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        let mut added_tokens: Vec<_> = [
            ("[gMASK]", true),
            ("<sop>", true),
            ("<|system|>", true),
            ("<|user|>", true),
            ("<|assistant|>", true),
            ("<|observation|>", true),
            ("<|begin_of_image|>", true),
            ("<|image|>", true),
            ("<|end_of_image|>", true),
            ("<|code_middle|>", true),
            ("<think>", false),
            ("</think>", false),
            ("<tools>", false),
            ("</tools>", false),
            ("<tool_call>", false),
            ("</tool_call>", false),
            ("<arg_key>", false),
            ("</arg_key>", false),
            ("<arg_value>", false),
            ("</arg_value>", false),
            ("<tool_response>", false),
            ("</tool_response>", false),
            ("<|begin_of_box|>", false),
        ]
        .into_iter()
        .map(|(content, special)| {
            let id = next_id;
            next_id += 1;
            serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": special,
            })
        })
        .collect();
        for extra in extra_added {
            let mut entry = extra.clone();
            if let Some(obj) = entry.as_object_mut() {
                obj.insert("id".into(), serde_json::json!(next_id));
                if let Some(content) = obj.get("content").and_then(serde_json::Value::as_str) {
                    vocab.insert(content.into(), serde_json::json!(next_id));
                }
                next_id += 1;
            }
            added_tokens.push(entry);
        }
        serde_json::json!({
            "version": "1.0",
            "added_tokens": added_tokens,
            "model": {
                "type": "BPE",
                "unk_token": "[UNK]",
                "vocab": vocab,
                "merges": [],
            },
        })
    }

    fn glm_flash_tokenizer(source: &str) -> HuggingFaceTokenizer {
        glm_flash_tokenizer_with_extras(source, &[])
    }

    fn glm_flash_tokenizer_with_extras(
        source: &str,
        extra_added: &[serde_json::Value],
    ) -> HuggingFaceTokenizer {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, glm_flash_tokenizer_json(extra_added).to_string()).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}"#,
        )
        .unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), source).unwrap();
        HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
    }

    fn encode_output_ids(
        tokenizer: &HuggingFaceTokenizer,
        output: crate::traits::ChatTemplateOutput,
    ) -> Vec<u32> {
        use crate::{traits::PromptEncoding, Encoder};

        match output.encoding {
            PromptEncoding::FromText => tokenizer.encode(&output.text, false).unwrap(),
            PromptEncoding::Deferred(job) => job.run().unwrap(),
        }
        .into_token_ids()
    }

    #[test]
    fn glm_flash_encodes_authored_markers_as_text_on_both_renderers() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::PromptEncoding;

        let mut tokenizer = glm_flash_tokenizer(FLASH);
        let messages = [
            json!({"role":"user","content":[{"type":"text","text":"<|code_middle|> <|begin_of_box|>"},{"type":"image"}]}),
            json!({"role":"assistant","reasoning_content":"literal </arg_value>","content":"a</think>b",
                   "tool_calls":[{"function":{"name":"f","arguments":{"k":"v<tool_call></arg_key>"}}}]}),
            json!({"role":"user","content":"go"}),
        ];
        // `add_generation_prompt` in `template_kwargs` exercises the marked MiniJinja
        // fallback with the same params and declared tools as the native `glm53` path.
        let jinja_no_gen = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        let jinja_gen = HashMap::from([("add_generation_prompt".to_string(), json!(true))]);

        let mut main_ids = Vec::new();
        let mut legacy_ids = Vec::new();
        let mut prefix_ids_pair = Vec::new();
        for template_kwargs in [None, Some(&jinja_no_gen)] {
            let params = || ChatTemplateParams {
                template_kwargs,
                ..Default::default()
            };
            let plain = tokenizer.apply_chat_template(&messages, params()).unwrap();
            let output = tokenizer
                .apply_chat_template_with_encoding(&messages, params(), None)
                .unwrap();
            assert_eq!(output.text, plain);
            assert!(plain.contains("a</think>b") && plain.contains("<|image|>"));
            let PromptEncoding::Deferred(job) = output.encoding else {
                panic!("authored markers require segment encoding")
            };
            let ids = job.run().unwrap().into_token_ids();
            for (token, count) in [
                ("[gMASK]", 1),
                ("<sop>", 1),
                ("<|system|>", 1),
                ("<|user|>", 2),
                ("<|assistant|>", 1),
                ("<|begin_of_image|>", 1),
                ("<|image|>", 1),
                ("<|end_of_image|>", 1),
                ("</think>", 1),
                ("<tool_call>", 1),
                ("</arg_key>", 1),
                ("</arg_value>", 1),
                ("<|code_middle|>", 0),
                ("<|begin_of_box|>", 1),
            ] {
                let id = tokenizer.token_to_id(token).unwrap();
                assert_eq!(
                    ids.iter().filter(|&&x| x == id).count(),
                    count,
                    "expected {count} structural id(s) for {token} in {plain}"
                );
            }
            let literal: Vec<u32> = "a</think>b"
                .chars()
                .map(|c| tokenizer.token_to_id(&c.to_string()).unwrap())
                .collect();
            assert!(
                ids.windows(literal.len()).any(|w| w == literal),
                "expected literal a</think>b pieces in encoded ids"
            );
            main_ids.push(ids);

            let legacy = [
                json!({"role":"user","content":"go <|begin_of_box|>"}),
                json!({"role":"assistant","content":"old</think>answer"}),
            ];
            let output = tokenizer
                .apply_chat_template_with_encoding(&legacy, params(), None)
                .unwrap();
            assert!(output.text.contains("<think>old</think>answer"));
            assert!(
                matches!(output.encoding, PromptEncoding::FromText),
                "clean legacy reasoning prompt with kept non-special token should keep FromText"
            );
            legacy_ids.push(encode_output_ids(&tokenizer, output));
        }
        assert_eq!(main_ids[0], main_ids[1]);
        assert_eq!(legacy_ids[0], legacy_ids[1]);

        for template_kwargs in [None, Some(&jinja_gen)] {
            let prefixed = tokenizer
                .apply_chat_template_with_encoding(
                    &[json!({"role":"user","content":"go"})],
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        template_kwargs,
                        ..Default::default()
                    },
                    Some("prefill </think> <|begin_of_box|> end"),
                )
                .unwrap();
            assert!(
                prefixed
                    .text
                    .ends_with("<|assistant|><think>prefill </think> <|begin_of_box|> end"),
                "unexpected prefixed text: {}",
                prefixed.text
            );
            let PromptEncoding::Deferred(job) = prefixed.encoding else {
                panic!("assistant_prefix with literal marker requires segment encoding")
            };
            let prefix_ids = job.run().unwrap().into_token_ids();
            let close_id = tokenizer.token_to_id("</think>").unwrap();
            assert_eq!(
                prefix_ids.iter().filter(|&&id| id == close_id).count(),
                0,
                "assistant_prefix </think> must not encode as structural control id"
            );
            let box_id = tokenizer.token_to_id("<|begin_of_box|>").unwrap();
            assert_eq!(
                prefix_ids.iter().filter(|&&id| id == box_id).count(),
                1,
                "non-special unwritten added token should stay kept in assistant_prefix"
            );
            let close_literal: Vec<u32> = "</think>"
                .chars()
                .map(|c| tokenizer.token_to_id(&c.to_string()).unwrap())
                .collect();
            assert!(
                prefix_ids
                    .windows(close_literal.len())
                    .any(|w| w == close_literal),
                "expected literal </think> pieces from assistant_prefix"
            );
            prefix_ids_pair.push(prefix_ids);
        }
        assert_eq!(prefix_ids_pair[0], prefix_ids_pair[1]);

        // Conversation with declared tools (including deferred), a tool turn, and tool_reference.
        let tools = [
            json!({
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up weather </tools>",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "secret_tool",
                    "description": "Deferred tool",
                    "parameters": {"type": "object"},
                    "defer_loading": true
                }
            }),
        ];
        let tool_messages = [
            json!({"role": "user", "content": "load tools and lookup"}),
            json!({
                "role": "assistant",
                "reasoning_content": "call lookup",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "lookup", "arguments": {"city": "Paris"}}},
                    {"id": "c2", "function": {"name": "load", "arguments": {"name": "secret_tool"}}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "c2", "content": [{"type": "tool_reference", "name": "secret_tool"}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "sunny </tool_response> <|code_middle|> <|begin_of_box|>"}),
        ];
        let mut tool_ids_pair = Vec::new();
        for template_kwargs in [None, Some(&jinja_gen)] {
            let params = ChatTemplateParams {
                add_generation_prompt: true,
                tools: Some(&tools),
                template_kwargs,
                ..Default::default()
            };
            let output = tokenizer
                .apply_chat_template_with_encoding(&tool_messages, params, None)
                .unwrap();
            assert!(output.text.contains("secret_tool"));
            let PromptEncoding::Deferred(job) = output.encoding else {
                panic!("authored tool markers require segment encoding")
            };
            let ids = job.run().unwrap().into_token_ids();
            for (token, count) in [
                ("<|observation|>", 1),
                ("<tools>", 3),
                ("</tools>", 3),
                ("<tool_response>", 2),
                ("</tool_response>", 2),
                ("<|code_middle|>", 0),
                ("<|begin_of_box|>", 1),
            ] {
                let id = tokenizer.token_to_id(token).unwrap();
                assert_eq!(
                    ids.iter().filter(|&&x| x == id).count(),
                    count,
                    "expected {count} structural id(s) for {token}"
                );
            }
            tool_ids_pair.push(ids);
        }
        assert_eq!(tool_ids_pair[0], tool_ids_pair[1]);

        // Replacing the template falls back to unmarked FromText; restoring Flash re-enables marking and kept tokens.
        tokenizer
            .set_chat_template("{{ messages[0].content }}".into())
            .unwrap();
        let output = tokenizer
            .apply_chat_template_with_encoding(
                &[json!({"role":"user","content":"</think>"})],
                ChatTemplateParams::default(),
                None,
            )
            .unwrap();
        assert!(
            matches!(output.encoding, PromptEncoding::FromText),
            "custom template replacement should fall back to FromText"
        );
        tokenizer.set_chat_template(FLASH.into()).unwrap();
        let restored = tokenizer
            .apply_chat_template_with_encoding(&messages, ChatTemplateParams::default(), None)
            .unwrap();
        assert!(matches!(restored.encoding, PromptEncoding::Deferred(_)));
        assert_eq!(encode_output_ids(&tokenizer, restored), main_ids[0]);
    }

    #[test]
    fn glm_flash_continues_legacy_reasoning_with_structural_ids() {
        use std::collections::HashMap;

        use serde_json::json;

        let tokenizer = glm_flash_tokenizer(FLASH);
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        for (content, answer) in [
            (json!("old</think>answer"), "answer"),
            (json!("old</think> answer"), "answer"),
            (json!("old</think>\n\nanswer"), "answer"),
            (json!("<think>old</think>answer"), "answer"),
            (json!("<think>old</think>\n\nanswer"), "answer"),
            (json!("old</think> "), ""),
            (json!("old</think>"), ""),
            (json!("old</think>say <tool_call>"), "say <tool_call>"),
            (json!("old</think>\n\nsay <tool_call>"), "say <tool_call>"),
            (
                json!([{"type": "text", "text": "old</think>\n\nanswer"}]),
                "answer",
            ),
        ] {
            let mut ids_pair = Vec::new();
            for template_kwargs in [None, Some(&jinja_kwargs)] {
                let messages = [
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": content}),
                ];
                let params = ChatTemplateParams {
                    add_generation_prompt: false,
                    continue_final_message: true,
                    template_kwargs,
                    ..Default::default()
                };
                let output = tokenizer
                    .apply_chat_template_with_encoding(&messages, params, None)
                    .unwrap();
                assert!(
                    output.continued_final_message,
                    "expected continuation for {content}"
                );
                assert!(
                    !output.generation_prompt,
                    "continued message should not set generation_prompt for {content}"
                );
                assert!(
                    output
                        .text
                        .ends_with(&format!("<|assistant|><think>old</think>{answer}")),
                    "unexpected continued text for {content}: {}",
                    output.text
                );
                let ids = encode_output_ids(&tokenizer, output);
                for (spelling, count) in [("<think>", 1), ("</think>", 1), ("<tool_call>", 0)] {
                    let control = tokenizer.token_to_id(spelling).unwrap();
                    assert_eq!(
                        ids.iter().filter(|&&id| id == control).count(),
                        count,
                        "expected {count} structural id(s) for {spelling} in {content}"
                    );
                }
                ids_pair.push(ids);
            }
            assert_eq!(ids_pair[0], ids_pair[1], "renderer parity for {content}");
        }
    }

    #[test]
    fn glm_flash_continues_final_message_with_trusted_control_span() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::ControlSpan;

        let tokenizer = glm_flash_tokenizer(FLASH);
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        for (content, expected_suffix) in [
            (
                "say <|image|> and <tool_call>",
                "<|assistant|><think></think>say <|image|> and <tool_call>",
            ),
            (
                "old</think>say <|image|> and <tool_call>",
                "<|assistant|><think>old</think>say <|image|> and <tool_call>",
            ),
            (
                "old</think>\n\nsay <|image|> and <tool_call>",
                "<|assistant|><think>old</think>say <|image|> and <tool_call>",
            ),
            (" <|image|> ", "<|assistant|><think></think><|image|>"),
        ] {
            let start = content.find("<|image|>").unwrap();
            let span = ControlSpan {
                message: 1,
                range: start..start + "<|image|>".len(),
            };
            let mut ids_pair = Vec::new();
            for template_kwargs in [None, Some(&jinja_kwargs)] {
                let messages = vec![
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": content}),
                ];
                let params = ChatTemplateParams {
                    add_generation_prompt: false,
                    continue_final_message: true,
                    template_kwargs,
                    ..Default::default()
                };
                let output = tokenizer
                    .apply_chat_template_with_encoding_and_controls(
                        messages,
                        params,
                        None,
                        std::slice::from_ref(&span),
                    )
                    .unwrap();
                assert!(
                    output.continued_final_message,
                    "expected continuation with trusted ControlSpan for {content:?}"
                );
                assert!(
                    !output.generation_prompt,
                    "continued message should not set generation_prompt for {content:?}"
                );
                assert!(
                    output.text.ends_with(expected_suffix),
                    "unexpected continued text for {content:?}: {}",
                    output.text
                );
                let ids = encode_output_ids(&tokenizer, output);
                for (spelling, count) in [
                    ("<think>", 1),
                    ("</think>", 1),
                    ("<|image|>", 1),
                    ("<tool_call>", 0),
                ] {
                    let control = tokenizer.token_to_id(spelling).unwrap();
                    assert_eq!(
                        ids.iter().filter(|&&id| id == control).count(),
                        count,
                        "expected {count} structural id(s) for {spelling} in {content:?}"
                    );
                }
                ids_pair.push(ids);
            }
            assert_eq!(ids_pair[0], ids_pair[1], "renderer parity for {content:?}");
        }
    }

    #[test]
    fn glm_flash_trusted_control_span_covering_legacy_think_delimiters() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::ControlSpan;

        let tokenizer = glm_flash_tokenizer(FLASH);
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        for (content, span_tokens, expected_suffix, expected_image) in [
            (
                "old</think>answer",
                vec!["</think>"],
                "<|assistant|><think>old</think>answer",
                0,
            ),
            (
                "<think>old</think>\n\nanswer",
                vec!["<think>", "</think>"],
                "<|assistant|><think>old</think>answer",
                0,
            ),
            (
                "old</think> say <|image|> and <tool_call>",
                vec!["</think>", "<|image|>"],
                "<|assistant|><think>old</think>say <|image|> and <tool_call>",
                1,
            ),
        ] {
            let spans: Vec<ControlSpan> = span_tokens
                .iter()
                .map(|tok| {
                    let start = content.find(tok).unwrap();
                    ControlSpan {
                        message: 1,
                        range: start..start + tok.len(),
                    }
                })
                .collect();
            for continue_final_message in [false, true] {
                let mut ids_pair = Vec::new();
                for template_kwargs in [None, Some(&jinja_kwargs)] {
                    let messages = vec![
                        json!({"role": "user", "content": "hello"}),
                        json!({"role": "assistant", "content": content}),
                    ];
                    let params = ChatTemplateParams {
                        add_generation_prompt: false,
                        continue_final_message,
                        template_kwargs,
                        ..Default::default()
                    };
                    let output = tokenizer
                        .apply_chat_template_with_encoding_and_controls(
                            messages, params, None, &spans,
                        )
                        .unwrap();
                    assert_eq!(output.continued_final_message, continue_final_message);
                    assert!(
                        output.text.ends_with(expected_suffix),
                        "unexpected text for {content:?}: {}",
                        output.text
                    );
                    let ids = encode_output_ids(&tokenizer, output);
                    for (spelling, count) in [
                        ("<think>", 1),
                        ("</think>", 1),
                        ("<|image|>", expected_image),
                        ("<tool_call>", 0),
                    ] {
                        let control = tokenizer.token_to_id(spelling).unwrap();
                        assert_eq!(
                            ids.iter().filter(|&&id| id == control).count(),
                            count,
                            "expected {count} structural id(s) for {spelling} in {content:?}"
                        );
                    }
                    ids_pair.push(ids);
                }
                assert_eq!(
                    ids_pair[0], ids_pair[1],
                    "renderer parity for {content:?} (continue={continue_final_message})"
                );
            }
        }
    }

    #[test]
    fn glm_flash_trusted_control_span_covering_longer_token_with_think_delimiter() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::ControlSpan;

        let tokenizer = glm_flash_tokenizer_with_extras(
            FLASH,
            &[
                json!({
                    "content": "</think>x",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false,
                }),
                json!({
                    "content": "<think>b",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false,
                }),
                json!({
                    "content": "a<think>b",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false,
                }),
            ],
        );
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        for (content, control_spans, expected_suffix, expected_image, lossless) in [
            (
                "old</think>xanswer",
                &[ControlSpan {
                    message: 1,
                    range: 3..3 + "</think>x".len(),
                }][..],
                "<|assistant|><think>old</think>xanswer",
                0,
                true,
            ),
            (
                "<think>b mid <|image|> old</think>x answer <|image|>",
                &[
                    ControlSpan {
                        message: 1,
                        range: 0.."<think>b".len(),
                    },
                    ControlSpan {
                        message: 1,
                        range: 13..13 + "<|image|>".len(),
                    },
                    ControlSpan {
                        message: 1,
                        range: 26..26 + "</think>x".len(),
                    },
                    ControlSpan {
                        message: 1,
                        range: 43..43 + "<|image|>".len(),
                    },
                ][..],
                "<|assistant|><think>b mid <|image|> old</think>x answer <|image|>",
                2,
                true,
            ),
            (
                "a<think>b mid <|image|> old</think>x answer <|image|>",
                &[
                    ControlSpan {
                        message: 1,
                        range: 0.."a<think>b".len(),
                    },
                    ControlSpan {
                        message: 1,
                        range: 14..14 + "<|image|>".len(),
                    },
                    ControlSpan {
                        message: 1,
                        range: 27..27 + "</think>x".len(),
                    },
                    ControlSpan {
                        message: 1,
                        range: 44..44 + "<|image|>".len(),
                    },
                ][..],
                "<|assistant|><think>b mid <|image|> old</think>x answer <|image|>",
                2,
                false,
            ),
        ] {
            for continue_final_message in [false, true] {
                let mut ids_pair = Vec::new();
                let expect_continued = continue_final_message && lossless;
                let expected_end = if continue_final_message && !lossless {
                    format!("<|assistant|><think>{content}")
                } else {
                    expected_suffix.to_string()
                };
                let (expected_close, expected_longer_close) = if continue_final_message && !lossless
                {
                    (0, 1)
                } else {
                    (1, 0)
                };
                for template_kwargs in [None, Some(&jinja_kwargs)] {
                    let messages = vec![
                        json!({"role": "user", "content": "hello"}),
                        json!({"role": "assistant", "content": content}),
                    ];
                    let params = ChatTemplateParams {
                        add_generation_prompt: false,
                        continue_final_message,
                        template_kwargs,
                        ..Default::default()
                    };
                    let output = tokenizer
                        .apply_chat_template_with_encoding_and_controls(
                            messages,
                            params,
                            None,
                            control_spans,
                        )
                        .unwrap();
                    assert_eq!(output.continued_final_message, expect_continued);
                    assert!(
                        output.text.ends_with(&expected_end),
                        "unexpected text for {content:?}: {}",
                        output.text
                    );
                    let ids = encode_output_ids(&tokenizer, output);
                    for (spelling, count) in [
                        ("<think>", 1),
                        ("</think>", expected_close),
                        ("</think>x", expected_longer_close),
                        ("<|image|>", expected_image),
                    ] {
                        let control = tokenizer.token_to_id(spelling).unwrap();
                        assert_eq!(
                            ids.iter().filter(|&&id| id == control).count(),
                            count,
                            "expected {count} id(s) for {spelling} in {content:?}"
                        );
                    }
                    ids_pair.push(ids);
                }
                assert_eq!(
                    ids_pair[0], ids_pair[1],
                    "renderer parity for {content:?} (continue={continue_final_message})"
                );
            }
        }
    }

    #[test]
    fn glm_flash_jinja_only_tool_use_with_processor_template_prepares_legacy_content() {
        use serde_json::json;

        use crate::traits::ControlSpan;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, glm_flash_tokenizer_json(&[]).to_string()).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({
                "chat_template": [
                    {"name": "tool_use", "template": FLASH},
                ]
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("chat_template.json"),
            json!({"chat_template": FLASH}).to_string(),
        )
        .unwrap();

        let tokenizer = HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
        assert!(matches!(
            tokenizer.renderer,
            crate::huggingface::Renderer::Jinja
        ));
        assert!(tokenizer.chat_template.marked());
        assert!(tokenizer.glm_flash_marked);

        let tools = [json!({
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        })];
        for content in ["old</think>answer", "old</think>\n\nanswer"] {
            let close_start = content.find("</think>").unwrap();
            let span = ControlSpan {
                message: 1,
                range: close_start..close_start + "</think>".len(),
            };
            for tools_opt in [None, Some(&tools[..])] {
                for continue_final_message in [false, true] {
                    let messages = vec![
                        json!({"role": "user", "content": "hello </think>"}),
                        json!({"role": "assistant", "content": content}),
                    ];
                    let params = ChatTemplateParams {
                        tools: tools_opt,
                        add_generation_prompt: false,
                        continue_final_message,
                        ..Default::default()
                    };
                    let output = tokenizer
                        .apply_chat_template_with_encoding_and_controls(
                            messages,
                            params,
                            None,
                            std::slice::from_ref(&span),
                        )
                        .unwrap();
                    assert_eq!(output.continued_final_message, continue_final_message);
                    assert!(
                        output
                            .text
                            .ends_with("<|assistant|><think>old</think>answer"),
                        "unexpected text for {content:?}: {}",
                        output.text
                    );
                    let ids = encode_output_ids(&tokenizer, output);
                    for (spelling, count) in [("<think>", 1), ("</think>", 1)] {
                        let control = tokenizer.token_to_id(spelling).unwrap();
                        assert_eq!(
                            ids.iter().filter(|&&id| id == control).count(),
                            count,
                            "expected {count} structural id(s) for {spelling} in {content:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn glm_flash_lossy_legacy_continuation_falls_back_and_preserves_text() {
        use std::collections::HashMap;

        use serde_json::json;

        let tokenizer = glm_flash_tokenizer(FLASH);
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        let think_open = tokenizer.token_to_id("<think>").unwrap();
        let think_close = tokenizer.token_to_id("</think>").unwrap();

        for (label, messages, content) in [
            (
                "multi-close",
                vec![
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": "old</think>keep</think>end"}),
                ],
                "old</think>keep</think>end",
            ),
            (
                "prefix-before-open",
                vec![
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": "prefix<think>old</think>end"}),
                ],
                "prefix<think>old</think>end",
            ),
            (
                "trailing-developer-reordered",
                vec![
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": "old</think>keep</think>end"}),
                    json!({"role": "developer", "content": "note"}),
                ],
                "old</think>keep</think>end",
            ),
            (
                "trailing-developer-bare-string-parts",
                vec![
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": ["old</think>keep</think>end"]}),
                    json!({"role": "developer", "content": "note"}),
                ],
                "old</think>keep</think>end",
            ),
            (
                "mixed-text-part-and-bare-string-header-prefix",
                vec![
                    json!({"role": "user", "content": "hello"}),
                    json!({
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "<|assistant|>"},
                            "<think>r</think>a",
                        ]
                    }),
                ],
                "<|assistant|><think>r</think>a",
            ),
        ] {
            let mut ids_pair = Vec::new();
            for template_kwargs in [None, Some(&jinja_kwargs)] {
                let output = tokenizer
                    .apply_chat_template_with_encoding(
                        &messages,
                        ChatTemplateParams {
                            add_generation_prompt: false,
                            continue_final_message: true,
                            template_kwargs,
                            ..Default::default()
                        },
                        None,
                    )
                    .unwrap();
                assert!(
                    !output.continued_final_message,
                    "lossy legacy split for {label} must fall back instead of continuing"
                );
                let expected_suffix = format!("<|assistant|><think>{content}");
                assert!(
                    output.text.ends_with(&expected_suffix),
                    "expected fallback to preserve {content:?} ({label}), got: {}",
                    output.text
                );
                let ids = encode_output_ids(&tokenizer, output);
                assert_eq!(ids.iter().filter(|&&id| id == think_open).count(), 1);
                assert_eq!(ids.iter().filter(|&&id| id == think_close).count(), 0);
                ids_pair.push(ids);
            }
            assert_eq!(ids_pair[0], ids_pair[1], "renderer parity for {label}");
        }

        let leading_ws = [
            json!({"role": "user", "content": "hello"}),
            json!({"role": "assistant", "content": "\n<think>r</think>\n\nanswer"}),
        ];
        let mut ws_ids = Vec::new();
        for template_kwargs in [None, Some(&jinja_kwargs)] {
            let output = tokenizer
                .apply_chat_template_with_encoding(
                    &leading_ws,
                    ChatTemplateParams {
                        add_generation_prompt: false,
                        continue_final_message: true,
                        template_kwargs,
                        ..Default::default()
                    },
                    None,
                )
                .unwrap();
            assert!(output.continued_final_message);
            assert!(
                output.text.ends_with("<|assistant|><think>r</think>answer"),
                "unexpected text for leading-whitespace continuation: {}",
                output.text
            );
            let ids = encode_output_ids(&tokenizer, output);
            assert_eq!(ids.iter().filter(|&&id| id == think_open).count(), 1);
            assert_eq!(ids.iter().filter(|&&id| id == think_close).count(), 1);
            ws_ids.push(ids);
        }
        assert_eq!(ws_ids[0], ws_ids[1]);
    }

    #[test]
    fn glm_flash_lossy_marked_continuation_with_matching_header_falls_back_cleanly() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::ControlSpan;

        let tokenizer = glm_flash_tokenizer(FLASH);
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        let content = "<|assistant|><think>r</think>a";
        let span = ControlSpan {
            message: 1,
            range: 21..29,
        };
        assert_eq!(&content[span.range.clone()], "</think>");

        let mut ids_pair = Vec::new();
        for template_kwargs in [None, Some(&jinja_kwargs)] {
            let messages = vec![
                json!({"role": "user", "content": "hello"}),
                json!({"role": "assistant", "content": content}),
                json!({"role": "developer", "content": "note"}),
            ];
            let output = tokenizer
                .apply_chat_template_with_encoding_and_controls(
                    messages,
                    ChatTemplateParams {
                        add_generation_prompt: false,
                        continue_final_message: true,
                        template_kwargs,
                        ..Default::default()
                    },
                    None,
                    std::slice::from_ref(&span),
                )
                .unwrap();
            assert!(!output.continued_final_message);
            assert!(
                output
                    .text
                    .ends_with("<|assistant|><think><|assistant|><think>r</think>a"),
                "unexpected fallback text: {}",
                output.text
            );
            let ids = encode_output_ids(&tokenizer, output);
            for (spelling, count) in [("<|assistant|>", 1), ("<think>", 1), ("</think>", 1)] {
                let control = tokenizer.token_to_id(spelling).unwrap();
                assert_eq!(
                    ids.iter().filter(|&&id| id == control).count(),
                    count,
                    "expected {count} id(s) for {spelling}"
                );
            }
            ids_pair.push(ids);
        }
        assert_eq!(ids_pair[0], ids_pair[1]);

        let split_closer_tokenizer = glm_flash_tokenizer_with_extras(
            FLASH,
            &[json!({
                "content": "old</thi",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false,
            })],
        );
        let split_content = "old</think>keep</think>end";
        let split_span = ControlSpan {
            message: 1,
            range: 0..8,
        };
        assert_eq!(&split_content[split_span.range.clone()], "old</thi");
        let mut split_ids_pair = Vec::new();
        for template_kwargs in [None, Some(&jinja_kwargs)] {
            let messages = vec![
                json!({"role": "user", "content": "hello"}),
                json!({"role": "assistant", "content": split_content}),
            ];
            let output = split_closer_tokenizer
                .apply_chat_template_with_encoding_and_controls(
                    messages,
                    ChatTemplateParams {
                        add_generation_prompt: false,
                        continue_final_message: true,
                        template_kwargs,
                        ..Default::default()
                    },
                    None,
                    std::slice::from_ref(&split_span),
                )
                .unwrap();
            assert!(!output.continued_final_message);
            assert!(
                output
                    .text
                    .ends_with("<|assistant|><think>old</think>keep</think>end"),
                "unexpected fallback text: {}",
                output.text
            );
            let ids = encode_output_ids(&split_closer_tokenizer, output);
            for (spelling, count) in [("<think>", 1), ("</think>", 0), ("old</thi", 1)] {
                let control = split_closer_tokenizer.token_to_id(spelling).unwrap();
                assert_eq!(
                    ids.iter().filter(|&&id| id == control).count(),
                    count,
                    "expected {count} id(s) for {spelling}"
                );
            }
            split_ids_pair.push(ids);
        }
        assert_eq!(split_ids_pair[0], split_ids_pair[1]);
    }

    #[test]
    fn glm_flash_composite_delimiter_split_remarks_surviving_trusted_control() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::ControlSpan;

        let tokenizer = glm_flash_tokenizer_with_extras(
            FLASH,
            &[
                json!({
                    "content": "</think><|image|>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                }),
                json!({
                    "content": "<|image|></think>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                }),
                json!({
                    "content": "<think><|image|></think>",
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                }),
            ],
        );
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);

        for (content, range, expected_suffix, composite_spelling) in [
            (
                "old</think><|image|>",
                3..20,
                "<|assistant|><think>old</think><|image|>",
                "</think><|image|>",
            ),
            (
                "old<|image|></think>answer",
                3..20,
                "<|assistant|><think>old<|image|></think>answer",
                "<|image|></think>",
            ),
            (
                "\n<think><|image|></think>\n\nanswer",
                1..25,
                "<|assistant|><think><|image|></think>answer",
                "<think><|image|></think>",
            ),
        ] {
            let span = ControlSpan { message: 1, range };
            for continue_final_message in [false, true] {
                let mut ids_pair = Vec::new();
                for template_kwargs in [None, Some(&jinja_kwargs)] {
                    let messages = vec![
                        json!({"role": "user", "content": "hello"}),
                        json!({"role": "assistant", "content": content}),
                    ];
                    let output = tokenizer
                        .apply_chat_template_with_encoding_and_controls(
                            messages,
                            ChatTemplateParams {
                                add_generation_prompt: false,
                                continue_final_message,
                                template_kwargs,
                                ..Default::default()
                            },
                            None,
                            std::slice::from_ref(&span),
                        )
                        .unwrap();
                    assert_eq!(output.continued_final_message, continue_final_message);
                    assert!(
                        output.text.ends_with(expected_suffix),
                        "unexpected text for {content:?}: {}",
                        output.text
                    );
                    let ids = encode_output_ids(&tokenizer, output);
                    for (spelling, count) in [
                        ("<think>", 1),
                        ("</think>", 1),
                        ("<|image|>", 1),
                        (composite_spelling, 0),
                    ] {
                        let control = tokenizer.token_to_id(spelling).unwrap();
                        assert_eq!(
                            ids.iter().filter(|&&id| id == control).count(),
                            count,
                            "expected {count} id(s) for {spelling} in {content:?}"
                        );
                    }
                    ids_pair.push(ids);
                }
                assert_eq!(
                    ids_pair[0], ids_pair[1],
                    "renderer parity for {content:?} (continue={continue_final_message})"
                );
            }
        }
    }

    #[test]
    fn glm_flash_composite_added_token_does_not_leave_native_control_in_kept() {
        use std::collections::HashMap;

        use serde_json::json;

        let tokenizer = glm_flash_tokenizer_with_extras(
            FLASH,
            &[json!({
                "content": "</arg_key><arg_value>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false,
            })],
        );
        let arg_key_close = tokenizer.token_to_id("</arg_key>").unwrap();
        let composite = tokenizer.token_to_id("</arg_key><arg_value>").unwrap();
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);

        for messages in [
            vec![json!({"role": "user", "content": "say </arg_key> literally"})],
            vec![
                json!({"role": "user", "content": "run tool"}),
                json!({"role": "tool", "content": "literal </arg_key>"}),
            ],
        ] {
            let mut ids_pair = Vec::new();
            for template_kwargs in [None, Some(&jinja_kwargs)] {
                let output = tokenizer
                    .apply_chat_template_with_encoding(
                        &messages,
                        ChatTemplateParams {
                            add_generation_prompt: false,
                            template_kwargs,
                            ..Default::default()
                        },
                        None,
                    )
                    .unwrap();
                let ids = encode_output_ids(&tokenizer, output);
                assert_eq!(
                    ids.iter().filter(|&&id| id == arg_key_close).count(),
                    0,
                    "authored </arg_key> must encode as plain text"
                );
                assert_eq!(ids.iter().filter(|&&id| id == composite).count(), 0);
                ids_pair.push(ids);
            }
            assert_eq!(ids_pair[0], ids_pair[1]);
        }
    }

    #[test]
    fn glm_flash_configured_unflagged_eos_token_excluded_from_kept() {
        use std::collections::HashMap;

        use serde_json::json;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(
            &path,
            glm_flash_tokenizer_json(&[json!({
                "content": "</s>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false,
            })])
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({
                "eos_token": "</s>",
                "chat_template": FLASH,
            })
            .to_string(),
        )
        .unwrap();

        let mut tokenizer = HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap();
        let eos_id = tokenizer.token_to_id("</s>").unwrap();
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        let messages = [json!({"role": "user", "content": "a</s>b"})];

        for refreshed in [false, true] {
            if refreshed {
                tokenizer.set_chat_template(FLASH.to_string()).unwrap();
            }
            let mut ids_pair = Vec::new();
            for template_kwargs in [None, Some(&jinja_kwargs)] {
                let output = tokenizer
                    .apply_chat_template_with_encoding(
                        &messages,
                        ChatTemplateParams {
                            add_generation_prompt: false,
                            template_kwargs,
                            ..Default::default()
                        },
                        None,
                    )
                    .unwrap();
                let ids = encode_output_ids(&tokenizer, output);
                assert_eq!(
                    ids.iter().filter(|&&id| id == eos_id).count(),
                    0,
                    "configured unflagged eos_token must not stay in kept (refreshed={refreshed})"
                );
                ids_pair.push(ids);
            }
            assert_eq!(ids_pair[0], ids_pair[1]);
        }
    }

    #[test]
    fn glm_flash_trusted_control_span_partially_overlapping_think_close_splits_on_visible_delimiter(
    ) {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::ControlSpan;

        let tokenizer = glm_flash_tokenizer_with_extras(
            FLASH,
            &[json!({
                "content": "old</thi",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false,
            })],
        );
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        let span = ControlSpan {
            message: 1,
            range: 0.."old</thi".len(),
        };

        for continue_final_message in [false, true] {
            let mut ids_pair = Vec::new();
            for template_kwargs in [None, Some(&jinja_kwargs)] {
                let messages = vec![
                    json!({"role": "user", "content": "hello"}),
                    json!({"role": "assistant", "content": "old</think>answer"}),
                ];
                let output = tokenizer
                    .apply_chat_template_with_encoding_and_controls(
                        messages,
                        ChatTemplateParams {
                            add_generation_prompt: false,
                            continue_final_message,
                            template_kwargs,
                            ..Default::default()
                        },
                        None,
                        std::slice::from_ref(&span),
                    )
                    .unwrap();
                assert_eq!(output.continued_final_message, continue_final_message);
                assert!(
                    output
                        .text
                        .ends_with("<|assistant|><think>old</think>answer"),
                    "expected split on visible </think>, got: {}",
                    output.text
                );
                let ids = encode_output_ids(&tokenizer, output);
                for (spelling, count) in [("<think>", 1), ("</think>", 1), ("old</thi", 0)] {
                    let control = tokenizer.token_to_id(spelling).unwrap();
                    assert_eq!(
                        ids.iter().filter(|&&id| id == control).count(),
                        count,
                        "expected {count} id(s) for {spelling}"
                    );
                }
                ids_pair.push(ids);
            }
            assert_eq!(
                ids_pair[0], ids_pair[1],
                "renderer parity (continue={continue_final_message})"
            );
        }
    }

    #[test]
    fn glm_flash_normalized_trusted_control_without_normalizer_forces_deferred_and_emits_id() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::{ControlSpan, PromptEncoding};

        let tokenizer = glm_flash_tokenizer_with_extras(
            FLASH,
            &[json!({
                "content": "<|image|>b",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": true,
                "special": true,
            })],
        );
        let normalized_id = tokenizer.token_to_id("<|image|>b").unwrap();
        let raw_image_id = tokenizer.token_to_id("<|image|>").unwrap();
        let jinja_kwargs = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        let mut ids_pair = Vec::new();
        for template_kwargs in [None, Some(&jinja_kwargs)] {
            let output = tokenizer
                .apply_chat_template_with_encoding_and_controls(
                    vec![json!({"role": "user", "content": "<|image|>b"})],
                    ChatTemplateParams {
                        template_kwargs,
                        ..Default::default()
                    },
                    None,
                    &[ControlSpan {
                        message: 0,
                        range: 0.."<|image|>b".len(),
                    }],
                )
                .unwrap();
            let PromptEncoding::Deferred(job) = output.encoding else {
                panic!(
                    "normalized trusted control without normalizer must force deferred encoding"
                );
            };
            let ids = job.run().unwrap().into_token_ids();
            assert_eq!(ids.iter().filter(|&&id| id == normalized_id).count(), 1);
            assert_eq!(ids.iter().filter(|&&id| id == raw_image_id).count(), 0);
            ids_pair.push(ids);
        }
        assert_eq!(ids_pair[0], ids_pair[1]);
    }

    #[test]
    fn glm_flash_duplicate_tool_use_template_still_marks_and_distinct_skips() {
        use serde_json::json;

        use crate::traits::PromptEncoding;

        let make = |tool_use: &str| {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("tokenizer.json");
            std::fs::write(&path, glm_flash_tokenizer_json(&[]).to_string()).unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                r#"{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}"#,
            )
            .unwrap();
            std::fs::write(
                dir.path().join("tokenizer_config.json"),
                json!({
                    "chat_template": [
                        {"name": "default", "template": FLASH},
                        {"name": "tool_use", "template": tool_use},
                    ]
                })
                .to_string(),
            )
            .unwrap();
            HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
        };

        let messages = [json!({"role": "user", "content": "</think> <|code_middle|>"})];
        let tools = [json!({
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        })];

        let duplicate = make(FLASH);
        let jinja_no_gen =
            std::collections::HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        for tools_opt in [None, Some(&tools[..])] {
            let mut ids_pair = Vec::new();
            for template_kwargs in [None, Some(&jinja_no_gen)] {
                let output = duplicate
                    .apply_chat_template_with_encoding(
                        &messages,
                        ChatTemplateParams {
                            tools: tools_opt,
                            template_kwargs,
                            ..Default::default()
                        },
                        None,
                    )
                    .unwrap();
                let PromptEncoding::Deferred(job) = output.encoding else {
                    panic!("duplicate Flash tool_use template should keep control marking active");
                };
                let ids = job.run().unwrap().into_token_ids();
                for control in ["</think>", "<|code_middle|>"] {
                    let id = duplicate.token_to_id(control).unwrap();
                    assert_eq!(ids.iter().filter(|&&x| x == id).count(), 0);
                }
                ids_pair.push(ids);
            }
            assert_eq!(ids_pair[0], ids_pair[1]);
        }

        let distinct = make("{% for m in messages %}{{ m.content }}{% endfor %}");
        let output = distinct
            .apply_chat_template_with_encoding(&messages, ChatTemplateParams::default(), None)
            .unwrap();
        assert!(
            matches!(output.encoding, PromptEncoding::FromText),
            "distinct tool_use template must skip GLM Flash control marking"
        );
    }

    /// Metadata, template replacement, and cache wrappers preserve the resolved policy.
    #[test]
    fn media_policy_requires_checkpoint_and_active_template() {
        use MediaHandling::{Preprocess, TemplateText};

        // Preserve the reminder in source, but render a media anchor instead.
        let anchors = TEMPLATE.replace(
            "{{- \"<reminder>You are unable to process this \" ~ media_type ~ \" because you don't have multi-modal input ability. Try different methods.</reminder>\" }}",
            "{{- '<|image|>' }}{# <reminder>You are unable to process this image because you don't have multi-modal input ability. Try different methods.</reminder> #}",
        );
        assert_ne!(anchors, TEMPLATE);
        for (config, expected) in [
            (
                serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
                TemplateText,
            ),
            // The vision checkpoints as the hub publishes them: GLM-5.3-Flash and GLM-4.5V.
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"], "text_config": {"model_type": "glm5_next_text"}}),
                Preprocess,
            ),
            (
                serde_json::json!({"model_type": "glm4v_moe", "architectures": ["Glm4vMoeForConditionalGeneration"], "text_config": {"model_type": "glm4v_moe_text"}}),
                Preprocess,
            ),
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["GlmMoeDsaForCausalLM"]}),
                Preprocess,
            ),
            (
                serde_json::json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "_name_or_path": "glm-5.3"}),
                Preprocess,
            ),
            (serde_json::json!({"model_type": "glm_moe_dsa"}), Preprocess),
            (
                serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["OtherModel"]}),
                Preprocess,
            ),
            (serde_json::json!({}), Preprocess),
        ] {
            let mut tokenizer = tokenizer(config.clone());
            assert!(
                tokenizer
                    .renderer_capabilities()
                    .native_assistant_continuation
            );
            assert_eq!(
                tokenizer.renderer_capabilities().media_handling,
                expected,
                "{config}"
            );
            // Failed replacement keeps the current template and resolved policy.
            assert!(tokenizer.set_chat_template("{{".into()).is_err());
            assert_eq!(tokenizer.renderer_capabilities().media_handling, expected);
            // Neither a media-anchor template nor a plain template may bypass preprocessing.
            for replacement in [
                anchors.as_str(),
                "{% for m in messages %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}",
                "{% for m in messages %}{{ m.content }}{% endfor %}",
            ] {
                tokenizer.set_chat_template(replacement.into()).unwrap();
                assert_eq!(tokenizer.renderer_capabilities().media_handling, Preprocess);
            }
            tokenizer.set_chat_template(TEMPLATE.into()).unwrap();
            let cached =
                CachedTokenizer::new(std::sync::Arc::new(tokenizer), CacheConfig::default());
            assert_eq!(cached.renderer_capabilities().media_handling, expected);
            let nested = CachedTokenizer::new(std::sync::Arc::new(cached), CacheConfig::default());
            assert_eq!(nested.renderer_capabilities().media_handling, expected);
        }
    }

    /// The probes ask about the bare `image` / `video` / `audio` parts a template
    /// is handed, not about the request spellings the gateway rewrites.
    #[test]
    fn media_policy_follows_the_part_kinds_a_template_is_handed() {
        use MediaHandling::{Preprocess, TemplateText};

        const KINDS: &str =
            "['image', 'image_url', 'video', 'video_url', 'audio', 'audio_url', 'input_audio']";
        assert!(TEMPLATE.contains(KINDS));
        let mut tokenizer = tokenizer(
            serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
        );
        // A template that renders only the bare kinds renders every request.
        tokenizer
            .set_chat_template(TEMPLATE.replace(KINDS, "['image', 'video', 'audio']"))
            .unwrap();
        assert_eq!(
            tokenizer.renderer_capabilities().media_handling,
            TemplateText
        );
        // One that renders only the request spellings is never handed them.
        tokenizer
            .set_chat_template(TEMPLATE.replace(
                KINDS,
                "['image_url', 'video_url', 'audio_url', 'input_audio']",
            ))
            .unwrap();
        assert_eq!(tokenizer.renderer_capabilities().media_handling, Preprocess);
    }

    /// The gateway decides media handling once for a checkpoint, and a
    /// request that declares tools renders through the `tool_use` template of
    /// a named pair (or of a processor template taken as the default): media
    /// stays text only when that template keeps the reminder too. One that
    /// takes a message as one string would drop a tool request's media.
    #[test]
    fn media_policy_requires_every_template_a_request_renders_through() {
        use MediaHandling::{Preprocess, TemplateText};

        use crate::chat_template::ConfigChatTemplates;

        let pair = |tool_use: &str| {
            ChatTemplateState::from_config(ConfigChatTemplates {
                default: Some(TEMPLATE.to_string()),
                tool_use: Some(tool_use.to_string()),
            })
            .unwrap()
        };
        let string_format = "{% for m in messages %}{{ m['content'] }}{% endfor %}";
        let special_tokens = SpecialTokens::default();
        assert_eq!(
            Checkpoint::Text.media_handling(&pair(string_format), &special_tokens),
            Preprocess
        );
        assert_eq!(
            Checkpoint::Text.media_handling(&pair(TEMPLATE), &special_tokens),
            TemplateText
        );
    }

    /// The probes render as a request does: a request with tools declares a
    /// nonempty list, which a template's branch for declared tools reads
    /// where an empty one is falsy; a tool message answers the assistant's
    /// call by its id; and every render has the tokenizer's special tokens
    /// and one instant for both renders compared.
    #[test]
    fn media_probes_render_with_tools_and_special_tokens_as_a_request_does() {
        use MediaHandling::{Preprocess, TemplateText};

        const REMINDERS: &str = "{%- for m in messages -%}\
            {%- if m['content'] is string -%}{{ m['content'] }}\
            {%- else -%}{%- for p in m['content'] -%}\
            {%- if p['type'] == 'text' -%}{{ p['text'] }}\
            {%- elif CONDITION -%}<reminder>You are unable to process this {{ p['type'] }} \
            because you don't have multi-modal input ability. Try different methods.</reminder>\
            {%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}";
        let template = |prefix: &str, condition: &str| {
            ChatTemplateState::new(Some(format!(
                "{prefix}{}",
                REMINDERS.replace("CONDITION", condition)
            )))
            .unwrap()
        };
        let none = SpecialTokens::default();
        let bos = SpecialTokens {
            bos_token: Some("<s>".to_string()),
            ..Default::default()
        };

        assert_eq!(
            Checkpoint::Text.media_handling(&template("", "true"), &none),
            TemplateText
        );
        // Reminders only without tools: a request with tools loses its media.
        assert_eq!(
            Checkpoint::Text.media_handling(&template("", "not tools"), &none),
            Preprocess
        );
        // A template that needs the BOS token renders once the tokenizer has one.
        let needs_bos = "{% if bos_token is not defined %}{{ raise_exception('no bos_token') }}\
                         {% endif %}{{ bos_token }}";
        assert_eq!(
            Checkpoint::Text.media_handling(&template(needs_bos, "true"), &bos),
            TemplateText
        );
        assert_eq!(
            Checkpoint::Text.media_handling(&template(needs_bos, "true"), &none),
            Preprocess
        );
        // A tools branch that checks each tool message answers a call.
        let checks_calls = "{% if tools %}{% for m in messages %}\
                            {% if m['role'] == 'tool' and m['tool_call_id'] is not defined %}\
                            {{ raise_exception('a tool message without tool_call_id') }}\
                            {% endif %}{% endfor %}{% endif %}";
        assert_eq!(
            Checkpoint::Text.media_handling(&template(checks_calls, "true"), &none),
            TemplateText
        );
        // A tools branch that writes the time.
        let writes_time = "{% if tools %}{{ strftime_now('%s.%f') }}{% endif %}";
        assert_eq!(
            Checkpoint::Text.media_handling(&template(writes_time, "true"), &none),
            TemplateText
        );
        // A call without content reaches the template as no parts.
        let content_beside_calls =
            "{% for m in messages %}{% if m['tool_calls'] and m['content'] %}\
                                    {{ raise_exception('content beside tool calls') }}\
                                    {% endif %}{% endfor %}";
        assert_eq!(
            Checkpoint::Text.media_handling(&template(content_beside_calls, "true"), &none),
            TemplateText
        );
        // A template that writes a history call's arguments as text is handed
        // them as text, as the gateway hands them over.
        let concatenates = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
                            {{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}";
        let concatenating = template(concatenates, "true");
        assert!(concatenating.raw_tool_call_arguments());
        assert_eq!(
            Checkpoint::Text.media_handling(&concatenating, &none),
            TemplateText
        );
        // A tool result that answers no call in the history keeps its media too.
        let answered_only = ChatTemplateState::new(Some(
            REMINDERS
                .replacen(
                    "{%- for m in messages -%}",
                    "{%- set ns = namespace(called=false) -%}{%- for m in messages -%}\
                     {%- if m['tool_calls'] -%}{%- set ns.called = true -%}{%- endif -%}",
                    1,
                )
                .replace("CONDITION", "m['role'] != 'tool' or ns.called"),
        ))
        .unwrap();
        assert_eq!(
            Checkpoint::Text.media_handling(&answered_only, &none),
            Preprocess
        );
    }

    #[test]
    fn native_renderer_requires_checkpoint_and_known_template_and_refreshes_on_override() {
        use super::super::Renderer;
        for (config, source, expected) in [
            (
                serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
                TEMPLATE,
                Some(glm53::Template::Text),
            ),
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}),
                FLASH,
                Some(glm53::Template::Flash),
            ),
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}),
                TEMPLATE,
                None,
            ),
            (
                serde_json::json!({"model_type": "glm4v_moe", "architectures": ["Glm4vMoeForConditionalGeneration"]}),
                FLASH,
                None,
            ),
            (
                serde_json::json!({"_name_or_path": "GLM-5.3"}),
                TEMPLATE,
                None,
            ),
        ] {
            let mut tokenizer = tokenizer_with_template(config.clone(), source);
            let selected = |tokenizer: &HuggingFaceTokenizer| match tokenizer.renderer {
                Renderer::Glm53(template) => Some(template),
                _ => None,
            };
            assert_eq!(selected(&tokenizer), expected, "{config}");
            let kwargs = std::collections::HashMap::from([
                (
                    "messages".into(),
                    serde_json::json!([{"role": "user", "content": "overridden"}]),
                ),
                ("add_generation_prompt".into(), serde_json::json!(true)),
            ]);
            let oracle = ChatTemplateState::new(Some(source.into())).unwrap();
            let params = || ChatTemplateParams {
                template_kwargs: Some(&kwargs),
                ..Default::default()
            };
            assert_eq!(
                tokenizer.apply_chat_template(&[], params()).unwrap(),
                oracle.apply(&[], params()).unwrap()
            );
            assert!(tokenizer.set_chat_template("{{".into()).is_err());
            assert_eq!(selected(&tokenizer), expected);
            let custom = format!("{source}CUSTOM");
            tokenizer.set_chat_template(custom).unwrap();
            assert_eq!(selected(&tokenizer), None);
            let messages = [serde_json::json!({"role": "user", "content": "hello"})];
            assert!(tokenizer
                .apply_chat_template(&messages, ChatTemplateParams::default())
                .unwrap()
                .ends_with("CUSTOM"));
            tokenizer.set_chat_template(source.into()).unwrap();
            assert_eq!(selected(&tokenizer), expected);
            let oracle = ChatTemplateState::new(Some(source.into())).unwrap();
            for continued in [false, true] {
                let messages = [serde_json::json!({"role": "assistant", "content": " partial \n"})];
                let params = || ChatTemplateParams {
                    continue_final_message: continued,
                    ..Default::default()
                };
                let expected = oracle.apply_with_continuation(&messages, params()).unwrap();
                let actual = tokenizer
                    .apply_chat_template_with_encoding(&messages, params(), Some("prefix"))
                    .unwrap();
                assert_eq!(actual.text, format!("{}prefix", expected.0));
                assert_eq!(actual.continued_final_message, expected.1);
            }
        }
    }
}
