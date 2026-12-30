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
    native::AddedTokens,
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
    const FLASH: &str = glm53::FLASH_TEMPLATE;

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

    fn added_entry(content: &str, special: bool, normalized: bool) -> serde_json::Value {
        serde_json::json!({
            "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": normalized, "special": special,
        })
    }

    fn glm_flash_tokenizer_json(extra_added: &[serde_json::Value]) -> serde_json::Value {
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), serde_json::json!(0));
        let mut next_id = 1u32;
        for ch in (' '..='~').chain(['\n']) {
            vocab.insert(ch.to_string(), serde_json::json!(next_id));
            next_id += 1;
        }
        let special_tokens = "[gMASK] <sop> <|system|> <|user|> <|assistant|> <|observation|> <|begin_of_image|> <|image|> <|end_of_image|> <|code_middle|>";
        let non_special_tokens = "<think> </think> <tools> </tools> <tool_call> </tool_call> <arg_key> </arg_key> <arg_value> </arg_value> <tool_response> </tool_response> <|begin_of_box|>";
        let added_tokens: Vec<_> = special_tokens
            .split_whitespace()
            .map(|c| added_entry(c, true, false))
            .chain(
                non_special_tokens
                    .split_whitespace()
                    .map(|c| added_entry(c, false, false)),
            )
            .chain(extra_added.iter().cloned())
            .enumerate()
            .map(|(i, mut entry)| {
                entry["id"] = serde_json::json!(next_id + i as u32);
                entry
            })
            .collect();
        serde_json::json!({
            "version": "1.0",
            "added_tokens": added_tokens,
            "model": {"type": "BPE", "unk_token": "[UNK]", "vocab": vocab, "merges": []},
        })
    }

    #[derive(Default)]
    struct FlashFixture<'a> {
        source: Option<&'a str>,
        extra_added: &'a [serde_json::Value],
        tokenizer_config: Option<serde_json::Value>,
        processor_template: Option<&'a str>,
        config: Option<&'a str>,
        tekken: bool,
    }

    fn flash_tokenizer_with(f: FlashFixture<'_>) -> HuggingFaceTokenizer {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, glm_flash_tokenizer_json(f.extra_added).to_string()).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            f.config.unwrap_or(r#"{"model_type":"glm5_next","architectures":["Glm5NextForConditionalGeneration"]}"#),
        )
        .unwrap();
        if let Some(source) = f.source {
            std::fs::write(dir.path().join("chat_template.jinja"), source).unwrap();
        }
        if let Some(cfg) = f.tokenizer_config {
            std::fs::write(dir.path().join("tokenizer_config.json"), cfg.to_string()).unwrap();
        }
        if let Some(proc_tpl) = f.processor_template {
            let body = serde_json::json!({"chat_template": proc_tpl}).to_string();
            std::fs::write(dir.path().join("chat_template.json"), body).unwrap();
        }
        if f.tekken {
            std::fs::write(dir.path().join("tekken.json"), "{}").unwrap();
        }
        HuggingFaceTokenizer::from_file(path.to_str().unwrap()).unwrap()
    }

    fn flash_tokenizer(extra_added: &[serde_json::Value]) -> HuggingFaceTokenizer {
        flash_tokenizer_with(FlashFixture {
            source: Some(FLASH),
            extra_added,
            ..Default::default()
        })
    }

    fn encode_output_ids(
        tok: &HuggingFaceTokenizer,
        output: crate::traits::ChatTemplateOutput,
    ) -> Vec<u32> {
        use crate::{traits::PromptEncoding, Encoder};
        match output.encoding {
            PromptEncoding::FromText => tok.encode(&output.text, false).unwrap(),
            PromptEncoding::Deferred(job) => job.run().unwrap(),
        }
        .into_token_ids()
    }

    fn find_spans(
        message: usize,
        content: &str,
        needles: &[&str],
    ) -> Vec<crate::traits::ControlSpan> {
        let mut cursor = 0;
        needles
            .iter()
            .map(|needle| {
                let start = cursor + content[cursor..].find(needle).unwrap();
                cursor = start + needle.len();
                crate::traits::ControlSpan {
                    message,
                    range: start..cursor,
                }
            })
            .collect()
    }

    fn assert_token_counts(
        tok: &HuggingFaceTokenizer,
        ids: &[u32],
        expected: &[(&str, usize)],
        ctx: &str,
    ) {
        for &(spelling, count) in expected {
            let id = tok.token_to_id(spelling).unwrap();
            assert_eq!(
                ids.iter().filter(|&&x| x == id).count(),
                count,
                "expected {count} id(s) for {spelling} ({ctx})"
            );
        }
    }

    struct ParityResult {
        text: String,
        continued: bool,
        generation_prompt: bool,
        deferred: bool,
        ids: Vec<u32>,
    }

    impl ParityResult {
        fn assert_counts(&self, tok: &HuggingFaceTokenizer, expected: &[(&str, usize)], ctx: &str) {
            assert_token_counts(tok, &self.ids, expected, ctx);
        }
    }

    fn assert_parity_with(
        tok: &HuggingFaceTokenizer,
        messages: &[serde_json::Value],
        params: ChatTemplateParams<'_>,
        prefix: Option<&str>,
        spans: &[crate::traits::ControlSpan],
        ctx: &str,
    ) -> ParityResult {
        use crate::traits::PromptEncoding;
        let jinja_kwargs = std::collections::HashMap::from([(
            "add_generation_prompt".to_string(),
            serde_json::json!(params.add_generation_prompt),
        )]);
        let run = |template_kwargs| {
            let p = ChatTemplateParams {
                template_kwargs,
                ..params
            };
            let out = if spans.is_empty() {
                tok.apply_chat_template_with_encoding(messages, p, prefix)
                    .unwrap()
            } else {
                tok.apply_chat_template_with_encoding_and_controls(
                    messages.to_vec(),
                    p,
                    prefix,
                    spans,
                )
                .unwrap()
            };
            let deferred = matches!(out.encoding, PromptEncoding::Deferred(_));
            let (text, continued, generation_prompt) = (
                out.text.clone(),
                out.continued_final_message,
                out.generation_prompt,
            );
            ParityResult {
                text,
                continued,
                generation_prompt,
                deferred,
                ids: encode_output_ids(tok, out),
            }
        };
        let (native, jinja) = (run(None), run(Some(&jinja_kwargs)));
        assert_eq!(native.text, jinja.text, "text parity ({ctx})");
        assert_eq!(native.continued, jinja.continued, "continued ({ctx})");
        assert_eq!(
            native.generation_prompt, jinja.generation_prompt,
            "gen_prompt ({ctx})"
        );
        assert_eq!(native.deferred, jinja.deferred, "encoding ({ctx})");
        assert_eq!(native.ids, jinja.ids, "token ids ({ctx})");
        native
    }

    fn assert_parity(
        tok: &HuggingFaceTokenizer,
        messages: &[serde_json::Value],
        params: ChatTemplateParams<'_>,
        spans: &[crate::traits::ControlSpan],
        ctx: &str,
    ) -> ParityResult {
        assert_parity_with(tok, messages, params, None, spans, ctx)
    }

    fn assistant_turn(content: serde_json::Value) -> [serde_json::Value; 2] {
        [
            serde_json::json!({"role": "user", "content": "hello"}),
            serde_json::json!({"role": "assistant", "content": content}),
        ]
    }

    fn cont_params(continue_final_message: bool) -> ChatTemplateParams<'static> {
        ChatTemplateParams {
            continue_final_message,
            ..Default::default()
        }
    }

    #[test]
    fn glm_flash_encodes_authored_markers_as_text_on_both_renderers() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::PromptEncoding;

        let mut tok = flash_tokenizer(&[]);
        let messages = [
            json!({"role":"user","content":[{"type":"text","text":"<|code_middle|> <|begin_of_box|>"},{"type":"image"}]}),
            json!({"role":"assistant","reasoning_content":"literal </arg_value>","content":"a</think>b",
                   "tool_calls":[{"function":{"name":"f","arguments":{"k":"v<tool_call></arg_key>"}}}]}),
            json!({"role":"user","content":"go"}),
        ];
        let main = assert_parity(
            &tok,
            &messages,
            ChatTemplateParams::default(),
            &[],
            "authored",
        );
        let jinja_no_gen = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        for template_kwargs in [None, Some(&jinja_no_gen)] {
            let p = ChatTemplateParams {
                template_kwargs,
                ..Default::default()
            };
            assert_eq!(main.text, tok.apply_chat_template(&messages, p).unwrap());
        }
        assert!(main.text.contains("a</think>b") && main.text.contains("<|image|>"));
        assert!(main.deferred, "authored markers require segment encoding");
        main.assert_counts(
            &tok,
            &[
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
            ],
            "authored",
        );
        let has_char_seq = |ids: &[u32], s: &str| {
            let seq: Vec<u32> = s
                .chars()
                .map(|c| tok.token_to_id(&c.to_string()).unwrap())
                .collect();
            ids.windows(seq.len()).any(|w| w == seq)
        };
        assert!(has_char_seq(&main.ids, "a</think>b"), "literal a</think>b");

        let legacy = [
            json!({"role":"user","content":"go <|begin_of_box|>"}),
            json!({"role":"assistant","content":"old</think>answer"}),
        ];
        let legacy_res = assert_parity(&tok, &legacy, ChatTemplateParams::default(), &[], "legacy");
        assert!(legacy_res.text.contains("<think>old</think>answer") && !legacy_res.deferred);

        let prefixed = assert_parity_with(
            &tok,
            &[json!({"role":"user","content":"go"})],
            ChatTemplateParams {
                add_generation_prompt: true,
                ..Default::default()
            },
            Some("prefill </think> <|begin_of_box|> end"),
            &[],
            "assistant_prefix",
        );
        assert!(prefixed
            .text
            .ends_with("<|assistant|><think>prefill </think> <|begin_of_box|> end"));
        assert!(prefixed.deferred && has_char_seq(&prefixed.ids, "</think>"));
        prefixed.assert_counts(
            &tok,
            &[("</think>", 0), ("<|begin_of_box|>", 1)],
            "assistant_prefix",
        );

        let tools = [
            json!({"type": "function", "function": {"name": "lookup", "description": "Look up weather </tools>",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}),
            json!({"type": "function", "function": {"name": "secret_tool", "description": "Deferred tool",
                   "parameters": {"type": "object"}, "defer_loading": true}}),
        ];
        let tool_messages = [
            json!({"role": "user", "content": "load tools and lookup"}),
            json!({"role": "assistant", "reasoning_content": "call lookup", "content": "", "tool_calls": [
                {"id": "c1", "function": {"name": "lookup", "arguments": {"city": "Paris"}}},
                {"id": "c2", "function": {"name": "load", "arguments": {"name": "secret_tool"}}}
            ]}),
            json!({"role": "tool", "tool_call_id": "c2", "content": [{"type": "tool_reference", "name": "secret_tool"}]}),
            json!({"role": "tool", "tool_call_id": "c1", "content": "sunny </tool_response> <|code_middle|> <|begin_of_box|>"}),
        ];
        let tool_params = ChatTemplateParams {
            add_generation_prompt: true,
            tools: Some(&tools),
            ..Default::default()
        };
        let tool_res = assert_parity(&tok, &tool_messages, tool_params, &[], "tools");
        assert!(tool_res.text.contains("secret_tool") && tool_res.deferred);
        tool_res.assert_counts(
            &tok,
            &[
                ("<|observation|>", 1),
                ("<tools>", 3),
                ("</tools>", 3),
                ("<tool_response>", 2),
                ("</tool_response>", 2),
                ("<|code_middle|>", 0),
                ("<|begin_of_box|>", 1),
            ],
            "tools",
        );

        tok.set_chat_template("{{ messages[0].content }}".into())
            .unwrap();
        let replaced = tok
            .apply_chat_template_with_encoding(
                &[json!({"role":"user","content":"</think>"})],
                ChatTemplateParams::default(),
                None,
            )
            .unwrap();
        assert!(matches!(replaced.encoding, PromptEncoding::FromText));
        tok.set_chat_template(FLASH.into()).unwrap();
        let restored = tok
            .apply_chat_template_with_encoding(&messages, ChatTemplateParams::default(), None)
            .unwrap();
        assert!(matches!(restored.encoding, PromptEncoding::Deferred(_)));
        assert_eq!(encode_output_ids(&tok, restored), main.ids);
    }

    #[test]
    fn glm_flash_legacy_continuations_split_lossless_and_fall_back_on_lossy() {
        use serde_json::json;

        let tok = flash_tokenizer(&[]);
        for (content, tail) in [
            (json!("old</think>answer"), "old</think>answer"),
            (json!("old</think> answer"), "old</think>answer"),
            (json!("old</think>\n\nanswer"), "old</think>answer"),
            (json!("<think>old</think>answer"), "old</think>answer"),
            (json!("<think>old</think>\n\nanswer"), "old</think>answer"),
            (json!("old</think> "), "old</think>"),
            (json!("old</think>"), "old</think>"),
            (
                json!("old</think>say <tool_call>"),
                "old</think>say <tool_call>",
            ),
            (
                json!("old</think>\n\nsay <tool_call>"),
                "old</think>say <tool_call>",
            ),
            (
                json!([{"type": "text", "text": "old</think>\n\nanswer"}]),
                "old</think>answer",
            ),
            (json!("\n<think>r</think>\n\nanswer"), "r</think>answer"),
        ] {
            let label = format!("lossless {content}");
            let res = assert_parity(
                &tok,
                &assistant_turn(content),
                cont_params(true),
                &[],
                &label,
            );
            assert!(res.continued && !res.generation_prompt, "{label}");
            assert!(
                res.text.ends_with(&format!("<|assistant|><think>{tail}")),
                "got: {}",
                res.text
            );
            res.assert_counts(
                &tok,
                &[("<think>", 1), ("</think>", 1), ("<tool_call>", 0)],
                &label,
            );
        }

        for (label, content, trailing_dev, expected) in [
            (
                "multi-close",
                json!("old</think>keep</think>end"),
                false,
                "old</think>keep</think>end",
            ),
            (
                "prefix-before-open",
                json!("prefix<think>old</think>end"),
                false,
                "prefix<think>old</think>end",
            ),
            (
                "trailing-dev-reordered",
                json!("old</think>keep</think>end"),
                true,
                "old</think>keep</think>end",
            ),
            (
                "trailing-dev-bare-parts",
                json!(["old</think>keep</think>end"]),
                true,
                "old</think>keep</think>end",
            ),
            (
                "mixed-parts-header-prefix",
                json!([{"type": "text", "text": "<|assistant|>"}, "<think>r</think>a"]),
                false,
                "<|assistant|><think>r</think>a",
            ),
        ] {
            let mut msgs = assistant_turn(content).to_vec();
            if trailing_dev {
                msgs.push(json!({"role": "developer", "content": "note"}));
            }
            let res = assert_parity(&tok, &msgs, cont_params(true), &[], label);
            assert!(!res.continued, "lossy split must fall back ({label})");
            assert!(
                res.text
                    .ends_with(&format!("<|assistant|><think>{expected}")),
                "got: {}",
                res.text
            );
            res.assert_counts(&tok, &[("<think>", 1), ("</think>", 0)], label);
        }
    }

    #[test]
    fn glm_flash_trusted_control_spans_preserve_structural_ids_across_splits_and_fallbacks() {
        use serde_json::json;

        let check_span = |tok: &HuggingFaceTokenizer,
                          content: &str,
                          needles: &[&str],
                          cont: bool,
                          expect_cont: bool,
                          tail: &str,
                          counts: &[(&str, usize)]| {
            let label = format!("{content:?} cont={cont}");
            let spans = find_spans(1, content, needles);
            let res = assert_parity(
                tok,
                &assistant_turn(json!(content)),
                cont_params(cont),
                &spans,
                &label,
            );
            assert_eq!(res.continued, expect_cont, "continued ({label})");
            assert_eq!(
                res.generation_prompt,
                cont && !expect_cont,
                "gen_prompt ({label})"
            );
            assert!(
                res.text.ends_with(&format!("<|assistant|><think>{tail}")),
                "got: {}",
                res.text
            );
            res.assert_counts(tok, counts, &label);
        };

        let base = flash_tokenizer(&[]);
        for (content, tail) in [
            (
                "say <|image|> and <tool_call>",
                "</think>say <|image|> and <tool_call>",
            ),
            (
                "old</think>say <|image|> and <tool_call>",
                "old</think>say <|image|> and <tool_call>",
            ),
            (
                "old</think>\n\nsay <|image|> and <tool_call>",
                "old</think>say <|image|> and <tool_call>",
            ),
            (" <|image|> ", "</think><|image|>"),
        ] {
            let counts = [
                ("<think>", 1),
                ("</think>", 1),
                ("<|image|>", 1),
                ("<tool_call>", 0),
            ];
            check_span(&base, content, &["<|image|>"], true, true, tail, &counts);
        }

        for (content, needles, tail, img) in [
            (
                "old</think>answer",
                &["</think>"][..],
                "old</think>answer",
                0,
            ),
            (
                "<think>old</think>\n\nanswer",
                &["<think>", "</think>"][..],
                "old</think>answer",
                0,
            ),
            (
                "old</think> say <|image|> and <tool_call>",
                &["</think>", "<|image|>"][..],
                "old</think>say <|image|> and <tool_call>",
                1,
            ),
        ] {
            let counts = [
                ("<think>", 1),
                ("</think>", 1),
                ("<|image|>", img),
                ("<tool_call>", 0),
            ];
            for cont in [false, true] {
                check_span(&base, content, needles, cont, cont, tail, &counts);
            }
        }

        let header = "<|assistant|><think>r</think>a";
        let mut header_msgs = assistant_turn(json!(header)).to_vec();
        header_msgs.push(json!({"role": "developer", "content": "note"}));
        let header_spans = find_spans(1, header, &["</think>"]);
        let header_res = assert_parity(
            &base,
            &header_msgs,
            cont_params(true),
            &header_spans,
            "lossy header",
        );
        assert!(
            !header_res.continued
                && header_res
                    .text
                    .ends_with("<|assistant|><think><|assistant|><think>r</think>a")
        );
        header_res.assert_counts(
            &base,
            &[("<|assistant|>", 1), ("<think>", 1), ("</think>", 1)],
            "lossy header",
        );

        // Regenerated tags and authored text have separate token boundaries,
        // even when a longer vocabulary entry crosses that boundary.
        let longer = flash_tokenizer(&[
            added_entry("</think>x", false, false),
            added_entry("<think>b", false, false),
            added_entry("a<think>b", false, false),
        ]);
        for (content, needles, tail, img, lossless) in [
            (
                "old</think>xanswer",
                &["</think>x"][..],
                "old</think>xanswer",
                0,
                true,
            ),
            (
                "<think>b mid <|image|> old</think>x answer <|image|>",
                &["<think>b", "<|image|>", "</think>x", "<|image|>"][..],
                "b mid <|image|> old</think>x answer <|image|>",
                2,
                true,
            ),
            (
                "a<think>b mid <|image|> old</think>x answer <|image|>",
                &["a<think>b", "<|image|>", "</think>x", "<|image|>"][..],
                "b mid <|image|> old</think>x answer <|image|>",
                2,
                false,
            ),
        ] {
            for cont in [false, true] {
                let fb = cont && !lossless;
                let counts = [
                    ("<think>", 1),
                    ("</think>", usize::from(!fb)),
                    ("</think>x", usize::from(fb)),
                    ("<|image|>", img),
                ];
                check_span(
                    &longer,
                    content,
                    needles,
                    cont,
                    cont && lossless,
                    if fb { content } else { tail },
                    &counts,
                );
            }
        }

        let composite = flash_tokenizer(&[
            added_entry("</think><|image|>", true, false),
            added_entry("<|image|></think>", true, false),
            added_entry("<think><|image|></think>", true, false),
        ]);
        for (content, token, tail) in [
            (
                "old</think><|image|>",
                "</think><|image|>",
                "old</think><|image|>",
            ),
            (
                "old<|image|></think>answer",
                "<|image|></think>",
                "old<|image|></think>answer",
            ),
            (
                "\n<think><|image|></think>\n\nanswer",
                "<think><|image|></think>",
                "<|image|></think>answer",
            ),
        ] {
            let counts = [
                ("<think>", 1),
                ("</think>", 1),
                ("<|image|>", 1),
                (token, 0),
            ];
            for cont in [false, true] {
                check_span(&composite, content, &[token], cont, cont, tail, &counts);
            }
        }

        let partial = flash_tokenizer(&[added_entry("old</thi", false, false)]);
        for (content, cont, expect_cont, tail, close, partial_cnt) in [
            ("old</think>answer", false, false, "old</think>answer", 1, 0),
            ("old</think>answer", true, true, "old</think>answer", 1, 0),
            (
                "prefix<think>old</think>end",
                true,
                false,
                "prefix<think>old</think>end",
                0,
                1,
            ),
            (
                "old</think>keep</think>end",
                true,
                false,
                "old</think>keep</think>end",
                0,
                1,
            ),
        ] {
            let counts = [
                ("<think>", 1),
                ("</think>", close),
                ("old</thi", partial_cnt),
            ];
            check_span(
                &partial,
                content,
                &["old</thi"],
                cont,
                expect_cont,
                tail,
                &counts,
            );
        }
    }

    #[test]
    fn glm_flash_kept_tokens_exclude_composite_and_configured_eos_and_honor_normalized_controls() {
        use serde_json::json;

        let composite = flash_tokenizer(&[added_entry("</arg_key><arg_value>", false, false)]);
        for messages in [
            vec![json!({"role": "user", "content": "say </arg_key> literally"})],
            vec![
                json!({"role": "user", "content": "run tool"}),
                json!({"role": "tool", "content": "literal </arg_key>"}),
            ],
        ] {
            let res = assert_parity(
                &composite,
                &messages,
                ChatTemplateParams::default(),
                &[],
                "composite kept",
            );
            res.assert_counts(
                &composite,
                &[("</arg_key>", 0), ("</arg_key><arg_value>", 0)],
                "composite kept",
            );
        }

        let mut eos = flash_tokenizer_with(FlashFixture {
            extra_added: &[added_entry("</s>", false, false)],
            tokenizer_config: Some(json!({"eos_token": "</s>", "chat_template": FLASH})),
            ..Default::default()
        });
        let eos_messages = [json!({"role": "user", "content": "a</s>b"})];
        for refreshed in [false, true] {
            if refreshed {
                eos.set_chat_template(FLASH.to_string()).unwrap();
            }
            let label = format!("eos refreshed={refreshed}");
            let res = assert_parity(
                &eos,
                &eos_messages,
                ChatTemplateParams::default(),
                &[],
                &label,
            );
            res.assert_counts(&eos, &[("</s>", 0)], &label);
        }

        let normalized = flash_tokenizer(&[added_entry("<|image|>b", true, true)]);
        let norm_spans = find_spans(0, "<|image|>b", &["<|image|>b"]);
        let norm_res = assert_parity(
            &normalized,
            &[json!({"role": "user", "content": "<|image|>b"})],
            ChatTemplateParams::default(),
            &norm_spans,
            "normalized control",
        );
        assert!(
            norm_res.deferred,
            "normalized trusted control must force deferred encoding"
        );
        norm_res.assert_counts(
            &normalized,
            &[("<|image|>b", 1), ("<|image|>", 0)],
            "normalized control",
        );
    }

    /// Only the parser sees the masked turn. The prompt and trusted spans stay intact.
    #[test]
    fn glm_flash_replay_distinguishes_literal_and_trusted_tags() {
        use serde_json::json;
        // The template's closing tag spans two adjacent control IDs.
        let tok = flash_tokenizer(&[
            added_entry("<think></", false, false),
            added_entry("think>", false, false),
        ]);
        let content = "Example: <think> <|assistant|> <tool_call> <think>";
        let mut out = tok
            .apply_chat_template_with_encoding_and_controls(
                assistant_turn(json!(content)).to_vec(),
                cont_params(true),
                None,
                &find_spans(1, content, &["<think>"]),
            )
            .unwrap();
        assert!(out.text.ends_with(content));
        assert_eq!(
            out.encoding.take_replay().as_deref(),
            Some("<|assistant|><think></think>Example: <think>  |assistant|>  tool_call>  think>")
        );
        assert_token_counts(
            &tok,
            &encode_output_ids(&tok, out),
            &[
                ("<think></", 1),
                ("think>", 1),
                ("<think>", 1),
                ("<|assistant|>", 1),
                ("<tool_call>", 0),
            ],
            "replay",
        );

        let kept = flash_tokenizer(&[added_entry("</think>x", false, false)]);
        let mut out = kept
            .apply_chat_template_with_encoding(
                &assistant_turn(json!("</think>x</think>x")),
                cont_params(true),
                None,
            )
            .unwrap();
        assert_eq!(
            out.encoding.take_replay().as_deref(),
            Some("<|assistant|><think> /think>x /think>x")
        );
        assert_token_counts(
            &kept,
            &encode_output_ids(&kept, out),
            &[("</think>x", 2), ("</think>", 0)],
            "kept",
        );

        let mut prefixed = tok
            .apply_chat_template_with_encoding(
                &[json!({"role":"user","content":"hello"})],
                ChatTemplateParams {
                    add_generation_prompt: true,
                    ..Default::default()
                },
                Some("literal </think>"),
            )
            .unwrap();
        assert_eq!(
            prefixed.encoding.take_replay().as_deref(),
            Some("<|assistant|><think>literal  /think>")
        );
    }

    /// GLM-4 models open `<|assistant|>` between the tool calls of one output.
    #[test]
    fn another_assistant_turn_ends_the_output_of_glm_5_but_not_of_glm_4() {
        for (model_type, architecture, ends) in [
            ("glm_moe_dsa", "GlmMoeDsaForCausalLM", true),
            ("glm5_next", "Glm5NextForConditionalGeneration", true),
            ("glm_loop", "GlmLoopForConditionalGeneration", true),
            ("glm4", "Glm4ForCausalLM", false),
            ("glm4_moe", "Glm4MoeForCausalLM", false),
        ] {
            let config = serde_json::json!({
                "model_type": model_type, "architectures": [architecture], "eos_token_id": 7,
            });
            let tok = flash_tokenizer_with(FlashFixture {
                config: Some(&config.to_string()),
                ..Default::default()
            });
            let mut expected = vec![7];
            expected.extend(ends.then(|| tok.token_to_id("<|assistant|>").unwrap()));
            assert_eq!(tok.eos_token_ids(), expected, "{model_type}");
        }
    }

    /// GLM-5.4 shares the Flash template and its control vocabulary.
    #[test]
    fn glm_loop_encodes_a_user_think_close_as_text() {
        let tok = flash_tokenizer_with(FlashFixture {
            config: Some(
                r#"{"model_type":"glm_loop","architectures":["GlmLoopForConditionalGeneration"]}"#,
            ),
            source: Some(FLASH),
            ..Default::default()
        });
        let res = assert_parity(
            &tok,
            &[serde_json::json!({"role":"user","content":"</think>"})],
            ChatTemplateParams::default(),
            &[],
            "glm_loop",
        );
        assert!(res.deferred);
        res.assert_counts(&tok, &[("</think>", 0)], "glm_loop");
    }

    /// Each contiguous template literal uses the same longest match on both paths.
    #[test]
    fn glm_flash_composite_controls_match_in_tool_history() {
        use serde_json::json;
        let counts = [
            ("</arg_key><arg_value>", 3),
            ("<think></think>", 1),
            ("<tool_response><tools>", 1),
            ("</tools></tool_response>", 1),
            (r"\n", 0),
            ("\n</tools>", 0),
            ("<|system|>Reasoning", 1),
            (", ", 3),
            ("\": ", 4),
        ];
        let tok = flash_tokenizer_with(FlashFixture {
            extra_added: &counts.map(|(s, _)| added_entry(s, false, false)),
            tokenizer_config: Some(
                json!({"chat_template": [{"name":"tool_use","template":FLASH}]}),
            ),
            processor_template: Some(FLASH),
            ..Default::default()
        });
        let tools = [
            json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}),
        ];
        let res = assert_parity(
            &tok,
            &[
                json!({"role":"user","content":"literal <think></think>"}),
                json!({"role":"assistant","content":"","tool_calls":[{"function":{"name":"lookup","arguments":{"k":"v"}}}]}),
                json!({"role":"tool","content":[{"type":"tool_reference","name":"lookup"}]}),
            ],
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
            &[],
            "composite tool history",
        );
        res.assert_counts(&tok, &counts, "composite tool history");
    }

    #[test]
    fn glm_flash_secondary_templates_mark_only_matching_flash_and_gate_jinja_fallback() {
        use std::collections::HashMap;

        use serde_json::json;

        use crate::traits::PromptEncoding;

        let tools = [
            json!({"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}),
        ];
        let processor_and_tool_use = flash_tokenizer_with(FlashFixture {
            tokenizer_config: Some(json!({"chat_template": [
                {"name": "default", "template": format!("{{# unused #}}{FLASH}")},
                {"name": "tool_use", "template": FLASH}
            ]})),
            processor_template: Some(FLASH),
            ..Default::default()
        });
        assert!(matches!(
            processor_and_tool_use.renderer,
            crate::huggingface::Renderer::Glm53(glm53::Template::Flash)
        ));
        assert!(
            processor_and_tool_use.chat_template.marked()
                && processor_and_tool_use
                    .chat_template
                    .glm_flash_marked(&ChatTemplateParams::default())
        );

        for tools_opt in [None, Some(&tools[..])] {
            for content in ["old</think>answer", "old</think>\n\nanswer"] {
                let spans = find_spans(1, content, &["</think>"]);
                for cont in [false, true] {
                    let msgs = [
                        json!({"role": "user", "content": "hello </think>"}),
                        json!({"role": "assistant", "content": content}),
                    ];
                    let p = ChatTemplateParams {
                        tools: tools_opt,
                        ..cont_params(cont)
                    };
                    let res = assert_parity(
                        &processor_and_tool_use,
                        &msgs,
                        p,
                        &spans,
                        "processor+tool_use",
                    );
                    assert_eq!(res.continued, cont);
                    assert!(
                        res.text.ends_with("<|assistant|><think>old</think>answer"),
                        "got: {}",
                        res.text
                    );
                    res.assert_counts(
                        &processor_and_tool_use,
                        &[("<think>", 1), ("</think>", 1)],
                        "processor+tool_use",
                    );
                }
            }
            let p = ChatTemplateParams {
                tools: tools_opt,
                ..cont_params(true)
            };
            let lossy = assert_parity(
                &processor_and_tool_use,
                &assistant_turn(json!("<|assistant|><think>r</think>a")),
                p,
                &[],
                "processor+tool_use lossy",
            );
            assert!(!lossy.continued);
            assert!(
                lossy
                    .text
                    .ends_with("<|assistant|><think><|assistant|><think>r</think>a"),
                "got: {}",
                lossy.text
            );
            lossy.assert_counts(
                &processor_and_tool_use,
                &[("<|assistant|>", 1), ("<think>", 1), ("</think>", 0)],
                "processor+tool_use lossy",
            );
        }

        let with_tool_use = |tool_use: &str, tekken: bool| {
            flash_tokenizer_with(FlashFixture {
                tokenizer_config: Some(json!({"chat_template": [
                    {"name": "default", "template": FLASH},
                    {"name": "tool_use", "template": tool_use},
                ]})),
                tekken,
                ..Default::default()
            })
        };

        let probe = [json!({"role": "user", "content": "</think> <|code_middle|>"})];
        let duplicate = with_tool_use(FLASH, false);
        for tools_opt in [None, Some(&tools[..])] {
            let p = ChatTemplateParams {
                tools: tools_opt,
                ..Default::default()
            };
            let res = assert_parity(&duplicate, &probe, p, &[], "dup tool_use");
            assert!(res.deferred);
            res.assert_counts(
                &duplicate,
                &[("</think>", 0), ("<|code_middle|>", 0)],
                "dup tool_use",
            );
        }

        let distinct = with_tool_use("{% for m in messages %}{{ m.content }}{% endfor %}", false);
        let out = distinct
            .apply_chat_template_with_encoding(&probe, ChatTemplateParams::default(), None)
            .unwrap();
        assert!(matches!(out.encoding, PromptEncoding::FromText));

        let mut tekken_custom = with_tool_use(
            "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
            true,
        );
        assert!(matches!(
            tekken_custom.renderer,
            crate::huggingface::Renderer::Jinja
        ));
        assert!(tekken_custom
            .chat_template
            .glm_flash_marked(&cont_params(true)));
        let jinja_no_gen = HashMap::from([("add_generation_prompt".to_string(), json!(false))]);
        let header = "<|assistant|><think>r</think>a";
        let continued = tekken_custom
            .apply_chat_template_with_encoding_and_controls(
                assistant_turn(json!(header)).to_vec(),
                cont_params(true),
                None,
                &find_spans(1, header, &["<think>", "</think>"]),
            )
            .unwrap();
        assert!(!continued.continued_final_message);
        assert!(continued
            .text
            .ends_with("<|assistant|><think><|assistant|><think>r</think>a"));
        let custom_params = ChatTemplateParams {
            tools: Some(&tools),
            template_kwargs: Some(&jinja_no_gen),
            ..cont_params(true)
        };
        assert!(!tekken_custom.chat_template.glm_flash_marked(&custom_params));
        let custom_cont = tekken_custom
            .apply_chat_template_with_encoding(
                &[
                    json!({"role": "user", "content": "hi"}),
                    json!({"role": "assistant", "content": "</think></think>"}),
                ],
                custom_params,
                None,
            )
            .unwrap();
        assert!(custom_cont.continued_final_message);
        assert_eq!(custom_cont.text, "user:hiassistant:</think></think>");

        tekken_custom.set_chat_template(FLASH.into()).unwrap();
        assert!(
            tekken_custom
                .chat_template
                .glm_flash_marked(&cont_params(true))
                && tekken_custom.kept.is_some()
        );
        tekken_custom
            .set_chat_template("{% for m in messages %}{{ m.content }}{% endfor %}".into())
            .unwrap();
        assert!(
            !tekken_custom
                .chat_template
                .glm_flash_marked(&cont_params(true))
                && tekken_custom.kept.is_none()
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
