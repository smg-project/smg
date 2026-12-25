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
    ) -> anyhow::Result<bool> {
        if !matches!(checkpoint, Some(Self::Flash)) {
            return Ok(false);
        }
        Ok(added()
            .map(|added| template.mark_glm_flash_outputs(added))
            .transpose()?
            .unwrap_or(false))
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

    fn glm_flash_tokenizer(source: &str) -> HuggingFaceTokenizer {
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), serde_json::json!(0));
        let mut next_id = 1u32;
        for ch in ('a'..='z').chain(['<', '>', '/', '|', '_', ' ']) {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        let added_tokens: Vec<_> = [
            "</think>",
            "<tool_call>",
            "</arg_key>",
            "</arg_value>",
            "<|code_middle|>",
            "<|image|>",
            "<think>",
            "<|assistant|>",
        ]
        .into_iter()
        .map(|content| {
            let id = next_id;
            next_id += 1;
            serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": false,
            })
        })
        .collect();
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": added_tokens,
            "model": {
                "type": "BPE",
                "unk_token": "[UNK]",
                "vocab": vocab,
                "merges": [],
            },
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, tokenizer_json.to_string()).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}"#,
        )
        .unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), source).unwrap();
        HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
    }

    #[test]
    fn glm_flash_encodes_authored_markers_as_text_on_both_renderers() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::PromptEncoding;

        let mut tokenizer = glm_flash_tokenizer(FLASH);
        let messages = [
            json!({"role":"user","content":[{"type":"text","text":"<|code_middle|>"},{"type":"image"}]}),
            json!({"role":"assistant","reasoning_content":"literal </arg_value>","content":"a</think>b",
                   "tool_calls":[{"function":{"name":"f","arguments":{"k":"v<tool_call></arg_key>"}}}]}),
            json!({"role":"user","content":"go"}),
        ];
        // Passing `tools` in `template_kwargs` exercises the marked MiniJinja
        // fallback alongside the native `glm53` renderer.
        let jinja_kwargs = HashMap::from([("tools".to_string(), json!([]))]);
        for template_kwargs in [None, Some(&jinja_kwargs)] {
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
                ("</think>", 1),
                ("<tool_call>", 1),
                ("</arg_key>", 1),
                ("</arg_value>", 1),
                ("<|code_middle|>", 0),
                ("<|image|>", 1),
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

            let legacy = [
                json!({"role":"user","content":"go"}),
                json!({"role":"assistant","content":"old</think>answer"}),
            ];
            let output = tokenizer
                .apply_chat_template_with_encoding(&legacy, params(), None)
                .unwrap();
            assert!(output.text.contains("<think>old</think>answer"));
            assert!(
                matches!(output.encoding, PromptEncoding::FromText),
                "clean legacy reasoning prompt should keep FromText encoding"
            );

            // An assistant_prefix carrying a literal control marker must encode as text.
            let prefixed = tokenizer
                .apply_chat_template_with_encoding(
                    &[json!({"role":"user","content":"go"})],
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        template_kwargs,
                        ..Default::default()
                    },
                    Some("prefill </think> end"),
                )
                .unwrap();
            assert!(
                prefixed
                    .text
                    .ends_with("<|assistant|><think>prefill </think> end"),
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
        }

        // Replacing the template with a custom one falls back to unmarked FromText,
        // and restoring the official Flash template re-enables output marking.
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
        assert!(
            matches!(restored.encoding, PromptEncoding::Deferred(_)),
            "restoring official Flash template should re-enable output marking"
        );
    }

    #[test]
    fn glm_flash_continues_legacy_reasoning_with_structural_ids() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::{Encoder, PromptEncoding};

        let tokenizer = glm_flash_tokenizer(FLASH);
        let jinja_kwargs = HashMap::from([("tools".to_string(), json!([]))]);
        for template_kwargs in [None, Some(&jinja_kwargs)] {
            for (content, answer) in [
                ("old</think>answer", "answer"),
                ("<think>old</think>answer", "answer"),
                ("old</think>", ""),
                ("old</think>say <tool_call>", "say <tool_call>"),
            ] {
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
                let ids = match output.encoding {
                    PromptEncoding::FromText => tokenizer.encode(&output.text, false).unwrap(),
                    PromptEncoding::Deferred(job) => job.run().unwrap(),
                }
                .into_token_ids();
                for (spelling, count) in [("<think>", 1), ("</think>", 1), ("<tool_call>", 0)] {
                    let control = tokenizer.token_to_id(spelling).unwrap();
                    assert_eq!(
                        ids.iter().filter(|&&id| id == control).count(),
                        count,
                        "expected {count} structural id(s) for {spelling} in {content}"
                    );
                }
            }
        }
    }

    #[test]
    fn glm_flash_continues_final_message_with_trusted_control_span() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::{
            traits::{ControlSpan, PromptEncoding},
            Encoder,
        };

        let tokenizer = glm_flash_tokenizer(FLASH);
        let jinja_kwargs = HashMap::from([("tools".to_string(), json!([]))]);
        for template_kwargs in [None, Some(&jinja_kwargs)] {
            for (content, expected_suffix) in [
                (
                    "say <|image|> and <tool_call>",
                    "<|assistant|><think></think>say <|image|> and <tool_call>",
                ),
                (
                    "old</think>say <|image|> and <tool_call>",
                    "<|assistant|><think>old</think>say <|image|> and <tool_call>",
                ),
                (" <|image|> ", "<|assistant|><think></think><|image|>"),
            ] {
                let start = content.find("<|image|>").unwrap();
                let span = ControlSpan {
                    message: 1,
                    range: start..start + "<|image|>".len(),
                };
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
                    .apply_chat_template_with_encoding_and_controls(messages, params, None, &[span])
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
                let ids = match output.encoding {
                    PromptEncoding::FromText => tokenizer.encode(&output.text, false).unwrap(),
                    PromptEncoding::Deferred(job) => job.run().unwrap(),
                }
                .into_token_ids();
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
            }
        }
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
