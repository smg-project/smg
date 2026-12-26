//! Checkpoint-specific GLM rendering and media behavior. A GLM MoE DSA
//! checkpoint (`model_type`
//! `glm_moe_dsa` with the `GlmMoeDsaForCausalLM` architecture, which the
//! text-only GLM-5.2 and GLM-5.3 releases carry) opts out of media processing
//! while its active template renders every media part as the official
//! `<reminder>` text; serving aliases, vision labels and the vision
//! checkpoints (`glm5_next`, `glm_loop`, `glm4v_moe`) do not.

use std::path::Path;

use crate::{
    chat_template::{
        render_instant, ChatTemplateContentFormat, ChatTemplateParams, ChatTemplateState,
    },
    encoders::glm53,
    traits::{MediaHandling, SpecialTokens, ToolCallArgumentsPolicies, ToolCallArgumentsPolicy},
};

/// Presence identifies the GLM text or vision checkpoint family. Media reminders
/// additionally require the active template to render them: the family's own
/// templates do, a replacement template may not.
pub(super) enum Checkpoint {
    /// Text-only GLM MoE DSA checkpoint (`glm_moe_dsa`, `GlmMoeDsaForCausalLM`).
    Text,
    /// GLM-5.3-Flash and GLM-5.4 vision checkpoints (`glm5_next` / `glm_loop`).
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
            // GLM-5.4 ships GLM-5.3-Flash's template and processor.
            "glm_loop" if has("GlmLoopForConditionalGeneration") => Some(Self::Flash),
            _ => None,
        }
    }

    fn renderer_for_source(&self, source: &str) -> Option<glm53::Template> {
        let template = glm53::Template::detect(source)?;
        match (self, template) {
            (Self::Text, glm53::Template::Text) | (Self::Flash, glm53::Template::Flash) => {
                Some(template)
            }
            (Self::Text, glm53::Template::Flash) | (Self::Flash, glm53::Template::Text) => None,
        }
    }

    /// Both identity and every active template (with and without tools) must
    /// match: earlier GLM releases share the text architecture, overrides may
    /// have different behavior, and a distinct secondary template stays on Jinja.
    pub(super) fn renderer(&self, template: &ChatTemplateState) -> Option<glm53::Template> {
        let no_tools = template
            .with_template_source_for_tools(false, |src| self.renderer_for_source(src))??;
        let with_tools = template
            .with_template_source_for_tools(true, |src| self.renderer_for_source(src))??;
        (no_tools == with_tools).then_some(no_tools)
    }

    /// Resolve historical tool-call argument fallback independently for
    /// requests without and with `tools` by exact match against the official
    /// GLM template for each slot (`default`/`processor` vs named `tool_use`).
    fn tool_call_arguments_policies(
        &self,
        template: &ChatTemplateState,
    ) -> ToolCallArgumentsPolicies {
        let policy_for = |has_tools| {
            let is_official = template
                .with_template_source_for_tools(has_tools, |src| {
                    self.renderer_for_source(src).is_some()
                })
                .unwrap_or(false);
            if is_official {
                ToolCallArgumentsPolicy::GlmObjectFallback
            } else {
                ToolCallArgumentsPolicy::StrictJson
            }
        };
        ToolCallArgumentsPolicies {
            without_tools: policy_for(false),
            with_tools: policy_for(true),
        }
    }

    /// Resolve both policies together so media probes see the same argument
    /// shape as the gateway, including when only one template is official.
    pub(super) fn policies(
        &self,
        template: &ChatTemplateState,
        special_tokens: &SpecialTokens,
    ) -> (MediaHandling, ToolCallArgumentsPolicies) {
        let arguments = self.tool_call_arguments_policies(template);
        let media = self.media_handling(template, special_tokens, arguments);
        (media, arguments)
    }

    /// Opt out of preprocessing only when the active template preserves
    /// reminders: the one a request without tools renders through and the
    /// one a request that declares tools does (a named `tool_use` template),
    /// since the gateway decides media handling once for both. The probes
    /// render with the tokenizer's `special_tokens`, as a request does.
    fn media_handling(
        &self,
        template: &ChatTemplateState,
        special_tokens: &SpecialTokens,
        arguments: ToolCallArgumentsPolicies,
    ) -> MediaHandling {
        if matches!(self, Self::Text)
            && [false, true].into_iter().all(|has_tools| {
                template.content_format_for_tools(has_tools) == ChatTemplateContentFormat::OpenAI
            })
            && renders_media_reminders(template, special_tokens, arguments)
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
fn renders_media_reminders(
    template: &ChatTemplateState,
    special_tokens: &SpecialTokens,
    policies: ToolCallArgumentsPolicies,
) -> bool {
    let one_tool = [serde_json::json!({"type": "function", "function": {
        "name": "probe", "description": "A probe.",
        "parameters": {"type": "object", "properties": {"probe": {"type": "string"}}}
    }})];
    // One instant for every render: a template that writes the time
    // (`strftime_now`) must not tell two renders apart by the clock alone.
    let now = render_instant();
    for tools in [None, Some(&[][..]), Some(&one_tool[..])] {
        // A tool message answers the assistant's call, whose arguments reach the
        // template as the gateway hands them over (as text, or parsed).
        let arguments = serde_json::json!({"probe": "probe"});
        let arguments = if policies
            .normalization(tools.is_some(), template.raw_tool_call_arguments())
            .is_none()
        {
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
    const FLASH: &str = include_str!("../../tests/fixtures/glm53/chat_template_flash.jinja");

    /// Load a minimal tokenizer with checkpoint metadata and the reference template.
    fn tokenizer(config: serde_json::Value) -> HuggingFaceTokenizer {
        tokenizer_with_template(config, TEMPLATE)
    }

    fn tokenizer_with_file(
        config: serde_json::Value,
        file: &str,
        contents: &str,
    ) -> HuggingFaceTokenizer {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#).unwrap();
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        std::fs::write(dir.path().join(file), contents).unwrap();
        HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
    }

    fn tokenizer_with_tokenizer_config(
        config: serde_json::Value,
        tokenizer_config: serde_json::Value,
    ) -> HuggingFaceTokenizer {
        tokenizer_with_file(
            config,
            "tokenizer_config.json",
            &tokenizer_config.to_string(),
        )
    }

    fn tokenizer_with_template(config: serde_json::Value, source: &str) -> HuggingFaceTokenizer {
        tokenizer_with_file(config, "chat_template.jinja", source)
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
            // The vision checkpoints as the hub publishes them: GLM-5.3-Flash, GLM-5.4 and GLM-4.5V.
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"], "text_config": {"model_type": "glm5_next_text"}}),
                Preprocess,
            ),
            (
                serde_json::json!({"model_type": "glm_loop", "architectures": ["GlmLoopForConditionalGeneration"], "text_config": {"model_type": "glm_loop_text"}}),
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

    /// Tool-call argument fallback follows the native GLM renderer, refreshes on
    /// `set_chat_template`, and is forwarded through cache wrappers.
    #[test]
    fn tool_call_arguments_policy_follows_native_glm_renderer() {
        use crate::traits::ToolCallArgumentsPolicy::{GlmObjectFallback, StrictJson};

        const TOJSON_TEMPLATE: &str = "{% for m in messages %}{% for tc in m.tool_calls | default([]) %}{{ tc.function.arguments | tojson }}{% endfor %}{% endfor %}";

        for (config, source, expected) in [
            (
                serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
                TEMPLATE,
                GlmObjectFallback,
            ),
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"], "text_config": {"model_type": "glm5_next_text"}}),
                FLASH,
                GlmObjectFallback,
            ),
            (
                serde_json::json!({"model_type": "glm_loop", "architectures": ["GlmLoopForConditionalGeneration"], "text_config": {"model_type": "glm_loop_text"}}),
                FLASH,
                GlmObjectFallback,
            ),
            (
                serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
                FLASH,
                StrictJson,
            ),
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"], "text_config": {"model_type": "glm5_next_text"}}),
                TEMPLATE,
                StrictJson,
            ),
            (
                serde_json::json!({"model_type": "glm_loop", "architectures": ["GlmLoopForConditionalGeneration"], "text_config": {"model_type": "glm_loop_text"}}),
                TEMPLATE,
                StrictJson,
            ),
            (
                serde_json::json!({"model_type": "glm4v_moe", "architectures": ["Glm4vMoeForConditionalGeneration"], "text_config": {"model_type": "glm4v_moe_text"}}),
                FLASH,
                StrictJson,
            ),
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["GlmMoeDsaForCausalLM"]}),
                TEMPLATE,
                StrictJson,
            ),
            (
                serde_json::json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "_name_or_path": "glm-5.3"}),
                TEMPLATE,
                StrictJson,
            ),
            (
                serde_json::json!({"model_type": "glm_moe_dsa"}),
                TEMPLATE,
                StrictJson,
            ),
            (
                serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["OtherModel"]}),
                TEMPLATE,
                StrictJson,
            ),
            (serde_json::json!({}), TEMPLATE, StrictJson),
        ] {
            let expected = ToolCallArgumentsPolicies::uniform(expected);
            let mut tokenizer = tokenizer_with_template(config.clone(), source);
            assert_eq!(
                tokenizer
                    .renderer_capabilities()
                    .tool_call_arguments_policies,
                expected,
                "initial policy should follow native GLM renderer for {config}"
            );
            assert!(
                tokenizer.set_chat_template("{{".into()).is_err(),
                "invalid template syntax must be rejected"
            );
            assert_eq!(
                tokenizer
                    .renderer_capabilities()
                    .tool_call_arguments_policies,
                expected,
                "failed template replacement must preserve tool argument policy for {config}"
            );
            let custom_comment = format!("{source}{{# custom #}}");
            for replacement in [
                "{% for m in messages %}{{ m.content }}{% endfor %}",
                TOJSON_TEMPLATE,
                custom_comment.as_str(),
            ] {
                tokenizer.set_chat_template(replacement.into()).unwrap();
                assert_eq!(
                    tokenizer
                        .renderer_capabilities()
                        .tool_call_arguments_policies,
                    ToolCallArgumentsPolicies::uniform(StrictJson),
                    "custom replacement template must use StrictJson for {config}"
                );
            }
            tokenizer.set_chat_template(source.into()).unwrap();
            assert_eq!(
                tokenizer
                    .renderer_capabilities()
                    .tool_call_arguments_policies,
                expected,
                "restoring official template must restore tool argument policy for {config}"
            );
            let cached =
                CachedTokenizer::new(std::sync::Arc::new(tokenizer), CacheConfig::default());
            assert_eq!(
                cached.renderer_capabilities().tool_call_arguments_policies,
                expected,
                "CachedTokenizer must forward tool argument policy for {config}"
            );
            let nested = CachedTokenizer::new(std::sync::Arc::new(cached), CacheConfig::default());
            assert_eq!(
                nested.renderer_capabilities().tool_call_arguments_policies,
                expected,
                "nested CachedTokenizer must forward tool argument policy for {config}"
            );
        }
    }

    /// A `tokenizer_config.json`-only GLM checkpoint that configures the
    /// official template solely under `tool_use` enables fallback only when a
    /// request declares `tools`, both with a plain `default` template and with
    /// no `default` template.
    #[test]
    fn tool_call_arguments_policies_match_named_tool_use_template_independently() {
        use crate::traits::ToolCallArgumentsPolicy::{GlmObjectFallback, StrictJson};

        const PLAIN_DEFAULT: &str = "{% for m in messages %}{{ m.content }}{% endfor %}";

        for (config, official, mismatched) in [
            (
                serde_json::json!({"model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"]}),
                TEMPLATE,
                FLASH,
            ),
            (
                serde_json::json!({"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"], "text_config": {"model_type": "glm5_next_text"}}),
                FLASH,
                TEMPLATE,
            ),
            (
                serde_json::json!({"model_type": "glm_loop", "architectures": ["GlmLoopForConditionalGeneration"], "text_config": {"model_type": "glm_loop_text"}}),
                FLASH,
                TEMPLATE,
            ),
        ] {
            for templates in [
                serde_json::json!([
                    {"name": "default", "template": PLAIN_DEFAULT},
                    {"name": "tool_use", "template": official},
                ]),
                serde_json::json!([
                    {"name": "tool_use", "template": official},
                ]),
            ] {
                let mut tokenizer = tokenizer_with_tokenizer_config(
                    config.clone(),
                    serde_json::json!({"chat_template": templates}),
                );
                let expected = ToolCallArgumentsPolicies {
                    without_tools: StrictJson,
                    with_tools: GlmObjectFallback,
                };
                assert_eq!(
                    tokenizer.renderer_capabilities().tool_call_arguments_policies,
                    expected,
                    "official tool_use template should enable fallback only with tools for {config}"
                );
                assert!(tokenizer.set_chat_template("{{".into()).is_err());
                assert_eq!(
                    tokenizer
                        .renderer_capabilities()
                        .tool_call_arguments_policies,
                    expected,
                    "failed override must preserve per-slot policies for {config}"
                );
                let cached = CachedTokenizer::new(
                    std::sync::Arc::new(tokenizer_with_tokenizer_config(
                        config.clone(),
                        serde_json::json!({"chat_template": templates}),
                    )),
                    CacheConfig::default(),
                );
                assert_eq!(
                    cached.renderer_capabilities().tool_call_arguments_policies,
                    expected,
                    "CachedTokenizer must forward split policies for {config}"
                );
                // Replacing the chat template collapses both slots uniformly.
                tokenizer.set_chat_template(PLAIN_DEFAULT.into()).unwrap();
                assert_eq!(
                    tokenizer
                        .renderer_capabilities()
                        .tool_call_arguments_policies,
                    ToolCallArgumentsPolicies::uniform(StrictJson),
                );
                tokenizer.set_chat_template(official.into()).unwrap();
                assert_eq!(
                    tokenizer
                        .renderer_capabilities()
                        .tool_call_arguments_policies,
                    ToolCallArgumentsPolicies::uniform(GlmObjectFallback),
                );
            }

            // A mismatched or modified `tool_use` template stays StrictJson in both slots.
            for non_matching in [mismatched.to_string(), format!("{official}{{# custom #}}")] {
                let tokenizer = tokenizer_with_tokenizer_config(
                    config.clone(),
                    serde_json::json!({
                        "chat_template": [
                            {"name": "default", "template": PLAIN_DEFAULT},
                            {"name": "tool_use", "template": non_matching},
                        ]
                    }),
                );
                assert_eq!(
                    tokenizer
                        .renderer_capabilities()
                        .tool_call_arguments_policies,
                    ToolCallArgumentsPolicies::uniform(StrictJson),
                    "non-matching tool_use template must keep StrictJson for {config}"
                );
            }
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

    fn text_media_handling(template: &ChatTemplateState, tokens: &SpecialTokens) -> MediaHandling {
        Checkpoint::Text.policies(template, tokens).0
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
            text_media_handling(&pair(string_format), &special_tokens),
            Preprocess
        );
        assert_eq!(
            text_media_handling(&pair(TEMPLATE), &special_tokens),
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
            text_media_handling(&template("", "true"), &none),
            TemplateText
        );
        // Reminders only without tools: a request with tools loses its media.
        assert_eq!(
            text_media_handling(&template("", "not tools"), &none),
            Preprocess
        );
        // A template that needs the BOS token renders once the tokenizer has one.
        let needs_bos = "{% if bos_token is not defined %}{{ raise_exception('no bos_token') }}\
                         {% endif %}{{ bos_token }}";
        assert_eq!(
            text_media_handling(&template(needs_bos, "true"), &bos),
            TemplateText
        );
        assert_eq!(
            text_media_handling(&template(needs_bos, "true"), &none),
            Preprocess
        );
        // A tools branch that checks each tool message answers a call.
        let checks_calls = "{% if tools %}{% for m in messages %}\
                            {% if m['role'] == 'tool' and m['tool_call_id'] is not defined %}\
                            {{ raise_exception('a tool message without tool_call_id') }}\
                            {% endif %}{% endfor %}{% endif %}";
        assert_eq!(
            text_media_handling(&template(checks_calls, "true"), &none),
            TemplateText
        );
        // A tools branch that writes the time.
        let writes_time = "{% if tools %}{{ strftime_now('%s.%f') }}{% endif %}";
        assert_eq!(
            text_media_handling(&template(writes_time, "true"), &none),
            TemplateText
        );
        // A call without content reaches the template as no parts.
        let content_beside_calls =
            "{% for m in messages %}{% if m['tool_calls'] and m['content'] %}\
                                    {{ raise_exception('content beside tool calls') }}\
                                    {% endif %}{% endfor %}";
        assert_eq!(
            text_media_handling(&template(content_beside_calls, "true"), &none),
            TemplateText
        );
        // A template that writes a history call's arguments as text is handed
        // them as text, as the gateway hands them over.
        let concatenates = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
                            {{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}";
        let concatenating = template(concatenates, "true");
        assert!(concatenating.raw_tool_call_arguments());
        assert_eq!(text_media_handling(&concatenating, &none), TemplateText);
        let mixed = ChatTemplateState::from_config(crate::chat_template::ConfigChatTemplates {
            default: Some(TEMPLATE.to_owned()),
            tool_use: Some(format!(
                "{concatenates}{}",
                REMINDERS.replace("CONDITION", "true")
            )),
        })
        .unwrap();
        assert_eq!(text_media_handling(&mixed, &none), TemplateText);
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
        assert_eq!(text_media_handling(&answered_only, &none), Preprocess);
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
                serde_json::json!({"model_type": "glm_loop", "architectures": ["GlmLoopForConditionalGeneration"]}),
                FLASH,
                Some(glm53::Template::Flash),
            ),
            (
                serde_json::json!({"model_type": "glm_loop", "architectures": ["GlmLoopForConditionalGeneration"]}),
                TEMPLATE,
                None,
            ),
            (
                serde_json::json!({"model_type": "glm_loop", "architectures": ["OtherModel"]}),
                FLASH,
                None,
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

    #[test]
    fn native_renderer_stays_on_jinja_when_secondary_template_is_distinct() {
        use super::super::Renderer;
        use crate::chat_template::ConfigChatTemplates;

        let load_pair = |tool_use: &str| {
            let templates = serde_json::json!({
                "chat_template": [
                    {"name": "default", "template": FLASH},
                    {"name": "tool_use", "template": tool_use},
                ]
            });
            tokenizer_with_file(
                serde_json::json!({
                    "model_type": "glm_loop",
                    "architectures": ["GlmLoopForConditionalGeneration"]
                }),
                "tokenizer_config.json",
                &templates.to_string(),
            )
        };

        let distinct = load_pair("{{ raise_exception('tools disabled') }}");
        assert!(
            matches!(distinct.renderer, Renderer::Jinja),
            "distinct tool_use template should keep Renderer::Jinja"
        );
        assert_eq!(
            distinct
                .renderer_capabilities()
                .tool_call_arguments_policies,
            ToolCallArgumentsPolicies {
                without_tools: ToolCallArgumentsPolicy::GlmObjectFallback,
                with_tools: ToolCallArgumentsPolicy::StrictJson,
            }
        );
        let messages = [serde_json::json!({"role": "user", "content": "hello"})];
        let tools = [serde_json::json!({
            "type": "function",
            "function": {
                "name": "ping",
                "description": "ping",
                "parameters": {"type": "object"}
            }
        })];
        let err = distinct
            .apply_chat_template(
                &messages,
                ChatTemplateParams {
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .expect_err("tool request should execute the distinct tool_use template");
        assert!(
            err.to_string().contains("tools disabled"),
            "expected tool_use template error, got: {err}"
        );

        let disagreeing = load_pair(TEMPLATE);
        assert!(
            matches!(disagreeing.renderer, Renderer::Jinja),
            "Flash default paired with Text tool_use template should keep Renderer::Jinja"
        );

        let matching = load_pair(FLASH);
        assert!(
            matches!(matching.renderer, Renderer::Glm53(glm53::Template::Flash)),
            "matching default and tool_use Flash templates should select Renderer::Glm53(Flash)"
        );

        let distinct_processor = ChatTemplateState::from_checkpoint(
            ConfigChatTemplates {
                default: Some(FLASH.to_string()),
                tool_use: None,
            },
            Some(format!("{FLASH}CUSTOM")),
        )
        .unwrap();
        assert_eq!(
            Checkpoint::Flash.renderer(&distinct_processor),
            None,
            "distinct processor template should keep Jinja rendering"
        );
    }
}
