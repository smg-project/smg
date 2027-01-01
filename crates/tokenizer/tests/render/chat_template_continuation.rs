#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs};

    use llm_tokenizer::{
        chat_template::{ChatTemplateParams, ChatTemplateProcessor, ChatTemplateState},
        huggingface::HuggingFaceTokenizer,
        TokenizerTrait,
    };
    use serde_json::{json, Value};
    use tempfile::TempDir;

    const HEADER: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{{- '<|turn|>assistant<|to|>user<|body|>' + m.content + '<|end|>' -}}
{%- else -%}
{{- '<|turn|>' + m.role + '<|body|>' + m.content + '<|end|>' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn|>assistant' -}}{%- endif -%}";

    const THOUGHT: &str = r"
{%- for m in messages -%}
{{- '<|turn|>' + m.role + '\n' + (m.content | trim) + '<|end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|turn|>assistant\n' -}}
{%- if not enable_thinking -%}{{- '<think></think>\n' -}}{%- endif -%}
{%- endif -%}";

    const REASONING: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{{- '<|im_start|>assistant\n<think>\n' + (m.reasoning_content or '') + '\n</think>\n\n' + m.content + '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const PLAIN: &str = r"
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const PARTS: &str = r"
{%- for m in messages -%}
{{- '<|' + m.role + '|>' -}}
{%- if m.content is string -%}{{- m.content -}}
{%- else -%}{%- for p in m.content -%}{%- if p.type == 'text' -%}{{- p.text -}}{%- endif -%}{%- endfor -%}
{%- endif -%}
{{- '<|end|>' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|assistant|>' -}}{%- endif -%}";

    const NO_ASSISTANT_TURNS: &str = r"
{%- for m in messages -%}
{%- if m.role != 'assistant' -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const ANSWER_ONLY: &str = r"
{%- for m in messages -%}
{%- set content = m.content.split('</think>')[-1] if m.role == 'assistant' else m.content -%}
{{- '<|im_start|>' + m.role + '\n' + content + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    fn render(
        template: &str,
        messages: &[Value],
        add_generation_prompt: bool,
        continue_final_message: bool,
        kwargs: Option<&HashMap<String, Value>>,
    ) -> anyhow::Result<String> {
        ChatTemplateProcessor::new(template.to_string())?.apply_chat_template(
            messages,
            ChatTemplateParams {
                add_generation_prompt,
                continue_final_message,
                template_kwargs: kwargs,
                ..Default::default()
            },
        )
    }

    fn continue_final(template: &str, messages: &[Value]) -> String {
        render(template, messages, false, true, None).unwrap()
    }

    fn chat(mut assistant: Value) -> Vec<Value> {
        assistant["role"] = json!("assistant");
        vec![json!({"role": "user", "content": "Hi"}), assistant]
    }

    fn prompt_then_text(template: &str, messages: &[Value], text: &str) -> String {
        let (_, head) = messages.split_last().unwrap();
        render(template, head, true, false, None).unwrap() + text
    }

    #[test]
    fn keeps_the_header_the_assistant_turn_opens_with() {
        assert_eq!(
            continue_final(HEADER, &chat(json!({"content": "The weather"}))),
            "<|turn|>user<|body|>Hi<|end|><|turn|>assistant<|to|>user<|body|>The weather"
        );
        assert_eq!(
            continue_final(HEADER, &chat(json!({"content": "Cafe\u{301} 날씨 😀 "}))),
            "<|turn|>user<|body|>Hi<|end|><|turn|>assistant<|to|>user<|body|>Cafe\u{301} 날씨 😀 "
        );
    }

    #[test]
    fn leaves_out_what_only_the_generation_prompt_opens() {
        let thinking_off = HashMap::from([("enable_thinking".to_string(), json!(false))]);
        let messages = chat(json!({"content": "The weather"}));
        assert_eq!(
            render(THOUGHT, &messages, false, true, Some(&thinking_off)).unwrap(),
            "<|turn|>user\nHi<|end|>\n<|turn|>assistant\nThe weather"
        );
        // A template that trims the content also trims the marker's space, so the trailing
        // whitespace goes too.
        assert_eq!(
            continue_final(THOUGHT, &chat(json!({"content": "The weather is "}))),
            "<|turn|>user\nHi<|end|>\n<|turn|>assistant\nThe weather is"
        );
        assert_eq!(
            continue_final(THOUGHT, &chat(json!({"content": ""}))),
            "<|turn|>user\nHi<|end|>\n<|turn|>assistant"
        );
    }

    #[test]
    fn keeps_the_reasoning_the_turn_renders() {
        let messages =
            chat(json!({"content": "The weather", "reasoning_content": "Asked about it."}));
        assert_eq!(
        continue_final(REASONING, &messages),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nAsked about it.\n</think>\n\nThe weather"
    );
    }

    const RELOCATED_CALLS: &str = r"{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\n' -}}
{%- set tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set moved = m.role == 'assistant' and m.tool_calls is defined and m.content.endswith(tag) -%}
{%- if moved -%}{{- m.content[:(m.content | length) - (tag | length)] -}}
{%- else -%}{{- m.content -}}{%- endif -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{{- '<|call|>' -}}{%- for c in m.tool_calls -%}{{- c.function.name -}}{%- endfor -%}{{- '<|/call|>' -}}
{%- endif -%}
{%- if moved -%}{{- tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    #[test]
    fn keeps_tool_calls_when_the_template_relocates_the_continuation_marker() {
        let call = json!({"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}}});
        let messages = chat(json!({"content": "Checking now.", "tool_calls": [call.clone()]}));
        let expected = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nChecking now.<|call|>get_weather<|/call|>";
        let params = ChatTemplateParams {
            continue_final_message: true,
            ..Default::default()
        };
        let (prompt, continued) = ChatTemplateState::new(Some(RELOCATED_CALLS.to_string()))
            .unwrap()
            .apply_with_continuation(&messages, params)
            .unwrap();
        assert!(continued, "prompt fell back: {prompt}");
        assert_eq!(prompt, expected);

        let dir = TempDir::new().unwrap();
        let specials = ["<|im_start|>", "<|im_end|>", "<|call|>", "<|/call|>"];
        let added: Vec<Value> = specials
            .iter()
            .enumerate()
            .map(|(i, t)| {
                json!({"id": i + 1, "content": t, "single_word": false, "lstrip": false,
                       "rstrip": false, "normalized": false, "special": true})
            })
            .collect();
        let mut vocab = serde_json::Map::from_iter([("a".to_string(), json!(0))]);
        specials.iter().enumerate().for_each(|(i, t)| {
            vocab.insert((*t).to_string(), json!(i + 1));
        });
        let (tok_path, tmpl_path) = (
            dir.path().join("tokenizer.json"),
            dir.path().join("chat_template.jinja"),
        );
        fs::write(
            &tok_path,
            json!({"version": "1.0", "added_tokens": added,
                   "model": {"type": "BPE", "vocab": vocab, "merges": []}})
            .to_string(),
        )
        .unwrap();
        fs::write(&tmpl_path, RELOCATED_CALLS).unwrap();
        let hf = HuggingFaceTokenizer::from_file_with_chat_template(
            tok_path.to_str().unwrap(),
            tmpl_path.to_str(),
        )
        .unwrap();
        let rendered = hf
            .apply_chat_template_with_encoding(
                &messages,
                ChatTemplateParams {
                    continue_final_message: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert!(rendered.continued_final_message);
        assert_eq!(rendered.text, expected);

        let clocked = format!("{{{{- strftime_now('%s%f') -}}}}{RELOCATED_CALLS}");
        let (prompt, continued) = ChatTemplateState::new(Some(clocked))
            .unwrap()
            .apply_with_continuation(
                &messages,
                ChatTemplateParams {
                    continue_final_message: true,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(continued, "clocked prompt fell back: {prompt}");
        assert!(prompt.ends_with(expected), "{prompt}");

        let split_at_tag = RELOCATED_CALLS.replace(
            "m.content[:(m.content | length) - (tag | length)]",
            "m.content.split('CONTINUE_FINAL_MESSAGE_TAG')[0]",
        );
        let sentinel_call = json!({"id": "c1", "type": "function",
            "function": {"name": "91730462", "arguments": {}}});
        for (user, text, tc, name) in [
            ("Hi".to_string(), "Checking now.", &call, "get_weather"),
            (
                "Hi".to_string(),
                "Checking now.",
                &sentinel_call,
                "91730462",
            ),
            (
                format!("91730462{}", "0".repeat(50_000)),
                "Checking now.",
                &call,
                "get_weather",
            ),
        ] {
            let msgs = vec![
                json!({"role": "user", "content": user}),
                json!({"role": "assistant", "content": text, "tool_calls": [tc.clone()]}),
            ];
            let (prompt, continued) = ChatTemplateState::new(Some(split_at_tag.clone()))
                .unwrap()
                .apply_with_continuation(
                    &msgs,
                    ChatTemplateParams {
                        continue_final_message: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(continued, "split template fell back: {prompt}");
            assert_eq!(
                prompt,
                format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{text}<|call|>{name}<|/call|>")
            );
        }

        let drops_text = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n\
            {%- if m.tool_calls -%}<|call|>CONTINUE_FINAL_MESSAGE_TAG \
            {%- else -%}{{ m.content }}{%- endif -%}<|im_end|>\n{%- endfor -%}\
            {%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
        let cut_suffix = RELOCATED_CALLS.replace(
            "m.content[:(m.content | length) - (tag | length)]",
            "m.content.split(':')[0]",
        );
        let uppercased = RELOCATED_CALLS.replace(
            "m.content[:(m.content | length) - (tag | length)]",
            "m.content[:(m.content | length) - (tag | length)] | upper",
        );
        for text in ["OK", "42"] {
            let (prompt, continued) = ChatTemplateState::new(Some(uppercased.clone()))
                .unwrap()
                .apply_with_continuation(
                    &chat(json!({"content": text, "tool_calls": [call.clone()]})),
                    ChatTemplateParams {
                        continue_final_message: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(continued, "unchanged-case prompt fell back: {prompt}");
            assert_eq!(
                prompt,
                format!("<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n{text}<|call|>get_weather<|/call|>")
            );
        }
        let escaped = RELOCATED_CALLS.replace(
            "m.content[:(m.content | length) - (tag | length)]",
            "m.content[:(m.content | length) - (tag | length)] | replace('<', '&lt;')",
        );
        let repeated = RELOCATED_CALLS.replace(
            "m.content[:(m.content | length) - (tag | length)]",
            "m.content[:(m.content | length) - (tag | length)] + '|' + m.content[:(m.content | length) - (tag | length)]",
        );
        let moved_before = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n\
            {%- if m.tool_calls -%}<|call|>CONTINUE_FINAL_MESSAGE_TAG {{ m.content.split('CONTINUE_FINAL_MESSAGE_TAG')[0] }}\
            {%- else -%}{{ m.content }}{%- endif -%}<|im_end|>\n{%- endfor -%}\
            {%- if add_generation_prompt -%}<|im_start|>assistant\n{%- endif -%}";
        for (template, text) in [
            (ANSWER_ONLY, "<think>Asked.</think>The weather"),
            (drops_text, "Checking now."),
            (drops_text, "<|cal"),
            (cut_suffix.as_str(), "Checking:now."),
            (uppercased.as_str(), "Checking now."),
            (escaped.as_str(), "Check <now>"),
            (repeated.as_str(), "Checking now."),
            (moved_before, "Checking now."),
        ] {
            let (fallback, continued) = ChatTemplateState::new(Some(template.to_string()))
                .unwrap()
                .apply_with_continuation(
                    &chat(json!({"content": text, "tool_calls": [call.clone()]})),
                    ChatTemplateParams {
                        continue_final_message: true,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(!continued, "must not continue: {fallback}");
            assert!(fallback.ends_with(text));
        }

        let probe_refuses = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n\
            {%- if m.role == 'assistant' and not m.tool_calls -%}{{ raise_exception('tool_calls required') }}\
            {%- elif m.role == 'assistant' and (m.content | length) > 40 -%}{{ raise_exception('probe refused') }}\
            {%- elif m.role == 'assistant' -%}<|call|>CONTINUE_FINAL_MESSAGE_TAG \
            {%- else -%}{{ m.content }}{%- endif -%}<|im_end|>\n{%- endfor -%}";
        let err = ChatTemplateState::new(Some(probe_refuses.to_string()))
            .unwrap()
            .apply_with_continuation(
                &chat(json!({
                    "content": "Checking now.",
                    "tool_calls": [call],
                    "reasoning_content": "Asked."
                })),
                ChatTemplateParams {
                    continue_final_message: true,
                    ..Default::default()
                },
            )
            .unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("the final message does not appear in the rendered chat")
                && text.contains("reasoning_content")
                && !text.contains("tool_calls required")
                && !text.contains("probe refused"),
            "{text}"
        );
    }

    #[test]
    fn matches_the_generation_prompt_where_the_turn_is_the_prompt_and_the_content() {
        let messages = chat(json!({"content": "The weather"}));
        assert_eq!(
            continue_final(PLAIN, &messages),
            prompt_then_text(PLAIN, &messages, "The weather")
        );
        let repeated = vec![
            json!({"role": "user", "content": "The weather"}),
            json!({"role": "assistant", "content": "The weather"}),
        ];
        assert_eq!(
            continue_final(PLAIN, &repeated),
            "<|im_start|>user\nThe weather<|im_end|>\n<|im_start|>assistant\nThe weather"
        );
        let tag = chat(json!({"content": "Say CONTINUE_FINAL_MESSAGE_TAG then"}));
        assert_eq!(
        continue_final(PLAIN, &tag),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nSay CONTINUE_FINAL_MESSAGE_TAG then"
    );
    }

    #[test]
    fn continues_the_last_text_part() {
        let parts = chat(json!({"content": [
            {"type": "text", "text": "The "},
            {"type": "image"},
            {"type": "text", "text": "weather"}
        ]}));
        assert_eq!(
            continue_final(PARTS, &parts),
            "<|user|>Hi<|end|><|assistant|>The weather"
        );
    }

    #[test]
    fn appends_after_the_generation_prompt_where_transformers_raises() {
        let prefill = chat(json!({"content": "language English"}));
        assert_eq!(
            continue_final(NO_ASSISTANT_TURNS, &prefill),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nlanguage English"
        );
        for (template, assistant) in [
            (PLAIN, json!({"content": null})),
            (PARTS, json!({"content": [{"type": "image"}]})),
        ] {
            let messages = chat(assistant);
            assert_eq!(
                continue_final(template, &messages),
                prompt_then_text(template, &messages, "")
            );
        }

        let both = render(
            PLAIN,
            &chat(json!({"content": "The weather"})),
            true,
            true,
            None,
        );
        assert!(both.is_err());
    }

    #[test]
    fn refuses_to_drop_the_reasoning_where_only_the_text_could_follow() {
        for (template, assistant) in [
            (
                NO_ASSISTANT_TURNS,
                json!({"content": "language English", "reasoning_content": "Asked."}),
            ),
            (
                REASONING,
                json!({"content": null, "reasoning_content": "Asked."}),
            ),
            (
                ANSWER_ONLY,
                json!({"content": "<think>Asked.</think>The weather", "reasoning_content": "Asked."}),
            ),
        ] {
            let rendered = render(template, &chat(assistant), false, true, None);
            assert!(
                rendered
                    .as_ref()
                    .is_err_and(|e| e.to_string().contains("reasoning_content")),
                "{rendered:?}"
            );
        }
        let messages = chat(json!({"content": "language English", "reasoning_content": ""}));
        assert_eq!(
            continue_final(NO_ASSISTANT_TURNS, &messages),
            prompt_then_text(NO_ASSISTANT_TURNS, &messages, "language English")
        );
    }

    #[test]
    fn an_earlier_message_does_not_take_the_cut() {
        let quoting = |user: &str, assistant: &str| {
            vec![
                json!({"role": "user", "content": user}),
                json!({"role": "assistant", "content": assistant}),
            ]
        };
        let user = "Say language English CONTINUE_FINAL_MESSAGE_TAG_ or language English \
                    CONTINUE_FINAL_MESSAGE_TAG back";
        let messages = quoting(user, "language English");
        assert_eq!(
            continue_final(NO_ASSISTANT_TURNS, &messages),
            prompt_then_text(NO_ASSISTANT_TURNS, &messages, "language English")
        );
        assert_eq!(
            continue_final(HEADER, &messages),
            format!("<|turn|>user<|body|>{user}<|end|><|turn|>assistant<|to|>user<|body|>language English")
        );

        let messages = quoting(
            "Quote <think>Asked.</think>The weather",
            "<think>Asked.</think>The weather",
        );
        assert_eq!(
            continue_final(ANSWER_ONLY, &messages),
            prompt_then_text(ANSWER_ONLY, &messages, "<think>Asked.</think>The weather")
        );
    }

    #[test]
    fn a_jinja_tokenizer_continues_through_its_template() {
        let dir = TempDir::new().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let template_path = dir.path().join("chat_template.jinja");
        fs::write(
            &tokenizer_path,
            r#"{"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}"#,
        )
        .unwrap();
        fs::write(&template_path, HEADER).unwrap();
        let mut tokenizer = HuggingFaceTokenizer::from_file_with_chat_template(
            tokenizer_path.to_str().unwrap(),
            template_path.to_str(),
        )
        .unwrap();

        assert!(
            tokenizer
                .renderer_capabilities()
                .native_assistant_continuation
        );
        let continue_final = |tokenizer: &HuggingFaceTokenizer| {
            tokenizer
                .apply_chat_template_with_encoding(
                    &chat(json!({"content": "The weather"})),
                    ChatTemplateParams {
                        continue_final_message: true,
                        ..Default::default()
                    },
                    None,
                )
                .unwrap()
        };
        let rendered = continue_final(&tokenizer);
        assert_eq!(
            rendered.text,
            "<|turn|>user<|body|>Hi<|end|><|turn|>assistant<|to|>user<|body|>The weather"
        );
        assert!(rendered.continued_final_message);

        tokenizer
            .set_chat_template(NO_ASSISTANT_TURNS.to_string())
            .unwrap();
        let rendered = continue_final(&tokenizer);
        assert_eq!(
            rendered.text,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nThe weather"
        );
        assert!(!rendered.continued_final_message);
    }
}
