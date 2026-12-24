#[cfg(test)]
mod tests {
    use std::{collections::HashMap, fs};

    use llm_tokenizer::{
        chat_template::{ChatTemplateParams, ChatTemplateProcessor},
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

    const MOVES_TAG_BEHIND_CALLS: &str = r#"
{%- macro parse_content(content) -%}
{%- if content is string -%}{{- content -}}
{%- else -%}{%- for p in content -%}{%- if p['type'] == 'text' -%}{{- p['text'] -}}{%- endif -%}{%- endfor -%}
{%- endif -%}
{%- endmacro -%}
{{- '<|im_start|>system\nAt: ' + strftime_now('%Y-%m-%d %H:%M:%S.%f') + '<|im_end|>\n' -}}
{%- for m in messages -%}
{{- '<|im_start|>' + m.role + '\n' -}}
{%- if m.role == 'assistant' -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = false -%}
{%- if m.content is defined -%}
{%- set content = parse_content(m.content) -%}
{%- if m.tool_calls is defined and content.endswith(_cfm_tag) -%}
{%- set _has_cfm = true -%}
{{- content[:(content | length) - (_cfm_tag | length)] -}}
{%- else -%}{{- content -}}{%- endif -%}
{%- endif -%}
{%- if m.tool_calls is defined -%}
{{- '<|tool_call_start|>[' -}}
{%- for tc in m.tool_calls -%}{{- tc['function']['name'] + '(' -}}
{%- for k, v in tc['function']['arguments'].items() -%}{{- k + "='" + v + "'" -}}{%- if not loop.last -%}{{- ', ' -}}{%- endif -%}{%- endfor -%}
{{- ')' -}}{%- if not loop.last -%}{{- ', ' -}}{%- endif -%}{%- endfor -%}
{{- ']<|tool_call_end|>' -}}
{%- endif -%}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- parse_content(m.content) + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}"#;

    const ANSWER_ONLY_WITH_CALLS: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{%- set content = m.content.split('</think>')[-1] -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.tool_calls is defined and content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- content[:(content | length) - (_cfm_tag | length)] if _has_cfm else content -}}
{%- if m.tool_calls is defined -%}{{- '<call>' + m.tool_calls[0].function.arguments.q + '</call>' -}}{%- endif -%}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    #[test]
    fn continues_behind_tool_calls_when_the_template_moves_the_marker() {
        let dir = TempDir::new().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let template_path = dir.path().join("chat_template.jinja");
        fs::write(
            &tokenizer_path,
            r#"{"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}"#,
        )
        .unwrap();
        fs::write(&template_path, MOVES_TAG_BEHIND_CALLS).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file_with_chat_template(
            tokenizer_path.to_str().unwrap(),
            template_path.to_str(),
        )
        .unwrap();
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
        });
        for content in [
            json!("Checking now."),
            json!([{"type": "text", "text": "Checking now."}]),
        ] {
            let messages = vec![
                json!({"role": "user", "content": "Weather in Paris?"}),
                json!({"role": "assistant", "content": content, "tool_calls": [call]}),
            ];
            let rendered = tokenizer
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
            assert!(
                rendered.text.ends_with(
                    "<|im_start|>user\nWeather in Paris?<|im_end|>\n\
                     <|im_start|>assistant\nChecking now.\
                     <|tool_call_start|>[get_weather(city='Paris')]<|tool_call_end|>"
                ),
                "{:?}",
                rendered.text
            );
        }

        // A template that strips part of the text must still fail even when calls quote it.
        let stripped = vec![
            json!({"role": "user", "content": "Quote <think>Asked.</think>The weather"}),
            json!({
                "role": "assistant",
                "content": "<think>Asked.</think>The weather",
                "reasoning_content": "Asked.",
                "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "echo",
                    "arguments": {"q": "<think>Asked.</think>The weather"}
                }}]
            }),
        ];
        let refused = render(ANSWER_ONLY_WITH_CALLS, &stripped, false, true, None);
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.to_string().contains("reasoning_content")),
            "{refused:?}"
        );
    }

    const PREFIX_OVERLAP_CALLS: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{{- '<|im_start|>assistant\n[lookup()]CONTINUE_FINAL_MESSAGE_TAG <|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const DROPS_TEXT_BESIDE_CALLS: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{{- '<|im_start|>assistant\n<call>' + m.tool_calls[0].function.name + '</call>CONTINUE_FINAL_MESSAGE_TAG <|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const REQUIRES_TOOL_CALLS: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{%- if m.tool_calls is not defined -%}{{ raise_exception('tool_calls required') }}{%- endif -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<|tool_call_start|>[' + m.tool_calls[0].function.name + '()]<|tool_call_end|>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const PROBE_RENDER_ERROR: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' -%}
{%- if m.content.startswith('Checking nowa') -%}{{ raise_exception('probe rejected') }}{%- endif -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.tool_calls is defined and m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{%- if m.tool_calls is defined -%}{{- '<call>' + m.tool_calls[0].function.name + '</call>' -}}{%- endif -%}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    #[test]
    fn rejects_prefix_overlap_and_dropped_text_beside_calls() {
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "lookup", "arguments": {}}
        });
        let overlap_with_reasoning = chat(json!({
            "content": "[",
            "reasoning_content": "plan",
            "tool_calls": [call]
        }));
        let refused = render(
            PREFIX_OVERLAP_CALLS,
            &overlap_with_reasoning,
            false,
            true,
            None,
        );
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.to_string().contains("reasoning_content")),
            "{refused:?}"
        );

        let overlap = chat(json!({"content": "[", "tool_calls": [call]}));
        assert_eq!(
            continue_final(PREFIX_OVERLAP_CALLS, &overlap),
            prompt_then_text(PREFIX_OVERLAP_CALLS, &overlap, "[")
        );

        let dropped = chat(json!({"content": "Checking now.", "tool_calls": [call]}));
        assert_eq!(
            continue_final(DROPS_TEXT_BESIDE_CALLS, &dropped),
            prompt_then_text(DROPS_TEXT_BESIDE_CALLS, &dropped, "Checking now.")
        );
    }

    #[test]
    fn keeps_calls_when_template_requires_tool_calls_and_propagates_probe_errors() {
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {}}
        });
        let dir = TempDir::new().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let template_path = dir.path().join("chat_template.jinja");
        fs::write(
            &tokenizer_path,
            r#"{"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}"#,
        )
        .unwrap();
        fs::write(&template_path, REQUIRES_TOOL_CALLS).unwrap();
        let tokenizer = HuggingFaceTokenizer::from_file_with_chat_template(
            tokenizer_path.to_str().unwrap(),
            template_path.to_str(),
        )
        .unwrap();
        let messages = chat(json!({"content": "Checking now. ", "tool_calls": [call]}));
        let rendered = tokenizer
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
        assert_eq!(
            rendered.text,
            "<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nChecking now. <|tool_call_start|>[get_weather()]<|tool_call_end|>"
        );

        let probe_err = render(PROBE_RENDER_ERROR, &messages, false, true, None);
        assert!(
            probe_err
                .as_ref()
                .is_err_and(|e| e.to_string().contains("probe rejected")),
            "{probe_err:?}"
        );
    }

    const TOJSON_BEFORE_CALLS: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content | tojson -}}{{- m.tool_calls | tojson -}}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const LITERAL_BEFORE_CALLS: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{{- '<|im_start|>assistant\n' + m.content.replace('CONTINUE_FINAL_MESSAGE_TAG ', 'XYZCONTINUE_FINAL_MESSAGE_TAG ') -}}
{{- '<call>' + m.tool_calls[0].function.name + '</call><|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    const LENGTH_LIMITED_CALLS: &str = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set content = m.content[:32] -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- content[:(content | length) - (_cfm_tag | length)] if _has_cfm else content -}}
{{- '<|tool_call_start|>[' + m.tool_calls[0].function.name + '()]<|tool_call_end|>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

    #[test]
    fn rejects_escaped_newline_cut_before_tool_calls() {
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "lookup", "arguments": {}}
        });
        let with_reasoning = chat(json!({
            "content": "OK\n",
            "reasoning_content": "plan",
            "tool_calls": [call]
        }));
        let refused = render(TOJSON_BEFORE_CALLS, &with_reasoning, false, true, None);
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.to_string().contains("reasoning_content")),
            "{refused:?}"
        );

        let plain = chat(json!({"content": "OK\n", "tool_calls": [call]}));
        assert_eq!(
            continue_final(TOJSON_BEFORE_CALLS, &plain),
            prompt_then_text(TOJSON_BEFORE_CALLS, &plain, "OK\n")
        );

        let literal = chat(json!({"content": "OK", "tool_calls": [call]}));
        assert_eq!(
            continue_final(LITERAL_BEFORE_CALLS, &literal),
            prompt_then_text(LITERAL_BEFORE_CALLS, &literal, "OK")
        );
    }

    #[test]
    fn keeps_calls_on_length_limited_template_and_large_boundary_input() {
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
        });
        let dir = TempDir::new().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let template_path = dir.path().join("chat_template.jinja");
        fs::write(
            &tokenizer_path,
            r#"{"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}"#,
        )
        .unwrap();
        fs::write(&template_path, LENGTH_LIMITED_CALLS).unwrap();
        let mut tokenizer = HuggingFaceTokenizer::from_file_with_chat_template(
            tokenizer_path.to_str().unwrap(),
            template_path.to_str(),
        )
        .unwrap();
        let messages = chat(json!({"content": "OK", "tool_calls": [call]}));
        let rendered = tokenizer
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
        assert_eq!(
            rendered.text,
            "<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\nOK<|tool_call_start|>[get_weather()]<|tool_call_end|>"
        );

        tokenizer
            .set_chat_template(MOVES_TAG_BEHIND_CALLS.to_string())
            .unwrap();
        let boundary_heavy = vec![
            json!({
                "role": "user",
                "content": format!("CONTINUE_FINAL_MESSAGE_BOUNDARY{}", "_".repeat(4000))
            }),
            json!({"role": "assistant", "content": "Checking now.", "tool_calls": [call]}),
        ];
        let rendered = tokenizer
            .apply_chat_template_with_encoding(
                &boundary_heavy,
                ChatTemplateParams {
                    continue_final_message: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert!(rendered.continued_final_message);
        assert!(rendered.text.ends_with(
            "<|im_start|>assistant\nChecking now.\
             <|tool_call_start|>[get_weather(city='Paris')]<|tool_call_end|>"
        ));

        let trimmed_marker_space = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- (m.content[:(m.content | length) - (_cfm_tag | length)] | trim) if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- ' ' + (_cfm_tag | trim) -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        assert_eq!(
            continue_final(
                trimmed_marker_space,
                &chat(json!({"content": "OK  ", "tool_calls": [call]}))
            ),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>get_weather()</call>"
        );

        let probe_loses_marker = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) and not m.content.startswith('Oa') -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if m.content.endswith(_cfm_tag) else m.content -}}
{{- '<call>' + m.tool_calls[0].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let lost = render(probe_loses_marker, &messages, false, true, None);
        assert!(
            lost.as_ref()
                .is_err_and(|e| e.to_string().contains("lost the marker")),
            "{lost:?}"
        );
    }

    #[test]
    fn rejects_literal_matching_call_name_and_accepts_arguments_only_calls() {
        let xyz_call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "XYZ", "arguments": {}}
        });
        let literal_with_reasoning = chat(json!({
            "content": "OK",
            "reasoning_content": "plan",
            "tool_calls": [xyz_call]
        }));
        let refused = render(
            LITERAL_BEFORE_CALLS,
            &literal_with_reasoning,
            false,
            true,
            None,
        );
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.to_string().contains("reasoning_content")),
            "{refused:?}"
        );
        let literal = chat(json!({"content": "OK", "tool_calls": [xyz_call]}));
        assert_eq!(
            continue_final(LITERAL_BEFORE_CALLS, &literal),
            prompt_then_text(LITERAL_BEFORE_CALLS, &literal, "OK")
        );

        let args_only = chat(json!({
            "content": "OK",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "echo", "arguments": {"q": "hi"}}
            }]
        }));
        assert_eq!(
            continue_final(ANSWER_ONLY_WITH_CALLS, &args_only),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>hi</call>"
        );
    }

    #[test]
    fn keeps_calls_when_trimmed_content_overlaps_separator_whitespace() {
        let template = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- (m.content[:(m.content | length) - (_cfm_tag | length)] | trim) if _has_cfm else m.content -}}
{{- '\n<call>' + m.tool_calls[0].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let dir = TempDir::new().unwrap();
        let tokenizer_path = dir.path().join("tokenizer.json");
        let template_path = dir.path().join("chat_template.jinja");
        fs::write(
            &tokenizer_path,
            r#"{"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}"#,
        )
        .unwrap();
        fs::write(&template_path, template).unwrap();
        let mut tokenizer = HuggingFaceTokenizer::from_file_with_chat_template(
            tokenizer_path.to_str().unwrap(),
            template_path.to_str(),
        )
        .unwrap();
        let call = json!({
            "id": "c1",
            "type": "function",
            "function": {"name": "lookup", "arguments": {}}
        });
        let messages = chat(json!({"content": "Data\n\n", "tool_calls": [call]}));
        let rendered = tokenizer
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
        assert_eq!(
            rendered.text,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nData\n<call>lookup()</call>"
        );

        tokenizer
            .set_chat_template(MOVES_TAG_BEHIND_CALLS.to_string())
            .unwrap();
        let many_calls: Vec<Value> = (0..500)
            .map(|i| {
                json!({
                    "id": format!("c{i}"),
                    "type": "function",
                    "function": {"name": format!("f{i:07}"), "arguments": {}}
                })
            })
            .collect();
        let rendered = tokenizer
            .apply_chat_template_with_encoding(
                &chat(json!({"content": "Checking now.", "tool_calls": many_calls})),
                ChatTemplateParams {
                    continue_final_message: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        assert!(rendered.continued_final_message);
        assert!(rendered.text.ends_with("f0000499()]<|tool_call_end|>"));
    }

    #[test]
    fn keeps_calls_regardless_of_argument_key_order() {
        for args in [
            json!({"limit": 1, "q": "search tips"}),
            json!({"q": "search tips", "limit": 1}),
        ] {
            let messages = chat(json!({
                "content": "OK",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": args}
                }]
            }));
            assert_eq!(
                continue_final(ANSWER_ONLY_WITH_CALLS, &messages),
                "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>search tips</call>"
            );
        }
    }

    #[test]
    fn probes_arguments_before_renaming_declared_tools() {
        let validates_tool_name = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- for tc in m.tool_calls -%}
{%- if tc.function.name != tools[0].function.name -%}{{ raise_exception('undeclared tool') }}{%- endif -%}
{%- endfor -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.name + '(' + m.tool_calls[0].function.arguments.q + ')</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let tools = [json!({
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        })];
        let messages = chat(json!({
            "content": "OK",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "lookup", "arguments": {"q": "hi"}}
            }]
        }));
        let out = ChatTemplateProcessor::new(validates_tool_name.to_string())
            .unwrap()
            .apply_chat_template(
                &messages,
                ChatTemplateParams {
                    add_generation_prompt: false,
                    continue_final_message: true,
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            out,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>lookup(hi)</call>"
        );
    }

    #[test]
    fn rejects_partial_tool_call_lists_before_marker() {
        let mk = |name: &str| {
            json!({
                "id": name,
                "type": "function",
                "function": {"name": name, "arguments": {}}
            })
        };
        let with_reasoning = chat(json!({
            "content": "OK",
            "reasoning_content": "plan",
            "tool_calls": [mk("lookup"), mk("fetch")]
        }));
        let refused = render(REQUIRES_TOOL_CALLS, &with_reasoning, false, true, None);
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.to_string().contains("reasoning_content")),
            "{refused:?}"
        );

        let last_call_only = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[-1].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let two = chat(json!({"content": "OK", "tool_calls": [mk("lookup"), mk("search")]}));
        assert_eq!(
            continue_final(last_call_only, &two),
            prompt_then_text(last_call_only, &two, "OK")
        );

        let first_and_last_only = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.name + '(),' + m.tool_calls[-1].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let three = chat(json!({
            "content": "OK",
            "tool_calls": [mk("lookup"), mk("middle"), mk("fetch")]
        }));
        assert_eq!(
            continue_final(first_and_last_only, &three),
            prompt_then_text(first_and_last_only, &three, "OK")
        );
    }

    #[test]
    fn renames_sole_declared_tool_with_empty_arguments_and_keeps_disjoint_schemas() {
        let single_call_guarded = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- for tc in m.tool_calls -%}
{%- if tc.function.name != tools[0].function.name -%}{{ raise_exception('undeclared tool') }}{%- endif -%}
{%- endfor -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let one_tool = [json!({
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object"}}
        })];
        let lookup_empty = chat(json!({
            "content": "OK",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "lookup", "arguments": {}}
            }]
        }));
        let out = ChatTemplateProcessor::new(single_call_guarded.to_string())
            .unwrap()
            .apply_chat_template(
                &lookup_empty,
                ChatTemplateParams {
                    add_generation_prompt: false,
                    continue_final_message: true,
                    tools: Some(&one_tool),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            out,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>lookup()</call>"
        );

        let disjoint_schemas = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- for tc in m.tool_calls -%}
{%- if tc.function.name == 'search' and 'q' not in tc.function.arguments -%}{{ raise_exception('search requires q') }}{%- endif -%}
{%- endfor -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let two_tools = [
            json!({"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}),
            json!({"type": "function", "function": {"name": "search", "parameters": {"type": "object", "required": ["q"]}}}),
        ];
        let ping_empty = chat(json!({
            "content": "OK",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "ping", "arguments": {}}
            }]
        }));
        let out = ChatTemplateProcessor::new(disjoint_schemas.to_string())
            .unwrap()
            .apply_chat_template(
                &ping_empty,
                ChatTemplateParams {
                    add_generation_prompt: false,
                    continue_final_message: true,
                    tools: Some(&two_tools),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            out,
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>ping()</call>"
        );
    }

    #[test]
    fn probes_narrower_arguments_when_all_leaf_mutation_trips_guard() {
        let guarded_limit = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- if m.tool_calls[0].function.arguments.limit > 1 -%}{{ raise_exception('limit exceeded') }}{%- endif -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.arguments.q + '</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        for args in [
            json!({"q": "hi", "limit": 1}),
            json!({"limit": 1, "q": "hi"}),
        ] {
            let messages = chat(json!({
                "content": "OK",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": args}
                }]
            }));
            assert_eq!(
                continue_final(guarded_limit, &messages),
                "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>hi</call>"
            );
        }

        let guarded_string_enum = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- if m.tool_calls[0].function.arguments.unit not in ['c', 'f'] -%}{{ raise_exception('bad unit') }}{%- endif -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.arguments.q + '</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let enum_and_text = chat(json!({
            "content": "OK",
            "tool_calls": [{
                "id": "c1",
                "type": "function",
                "function": {"name": "weather", "arguments": {"unit": "c", "q": "Paris"}}
            }]
        }));
        assert_eq!(
            continue_final(guarded_string_enum, &enum_and_text),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>Paris</call>"
        );
    }

    #[test]
    fn verifies_empty_arg_pairs_and_middle_calls_without_name_substrings() {
        let args_tojson = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{%- for tc in m.tool_calls -%}{{- tc.function.arguments | tojson -}}{%- endfor -%}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let pair_with_empty = chat(json!({
            "content": "OK",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "list", "arguments": {"prefix": "x"}}},
                {"id": "c2", "type": "function", "function": {"name": "list", "arguments": {}}}
            ]
        }));
        assert_eq!(
            continue_final(args_tojson, &pair_with_empty),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK{\"prefix\": \"x\"}{}"
        );

        let args_only_all = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{%- for tc in m.tool_calls -%}{{- '<call>' + tc.function.arguments.q + '</call>' -}}{%- endfor -%}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let three_search = chat(json!({
            "content": "OK",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "search", "arguments": {"q": "search tips"}}},
                {"id": "c2", "type": "function", "function": {"name": "search", "arguments": {"q": "cats"}}},
                {"id": "c3", "type": "function", "function": {"name": "search", "arguments": {"q": "dogs"}}}
            ]
        }));
        assert_eq!(
            continue_final(args_only_all, &three_search),
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nOK<call>search tips</call><call>cats</call><call>dogs</call>"
        );

        let first_and_last_names = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.name + '(),' + m.tool_calls[-1].function.name + '()</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let overlapping_names = chat(json!({
            "content": "OK",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "call", "arguments": {}}},
                {"id": "c2", "type": "function", "function": {"name": "all", "arguments": {}}},
                {"id": "c3", "type": "function", "function": {"name": "fetch", "arguments": {}}}
            ]
        }));
        assert_eq!(
            continue_final(first_and_last_names, &overlapping_names),
            prompt_then_text(first_and_last_names, &overlapping_names, "OK")
        );

        let args_only_first_last = r"
{%- for m in messages -%}
{%- if m.role == 'assistant' and m.tool_calls is defined -%}
{%- set _cfm_tag = 'CONTINUE_FINAL_MESSAGE_TAG ' -%}
{%- set _has_cfm = m.content.endswith(_cfm_tag) -%}
{{- '<|im_start|>assistant\n' -}}
{{- m.content[:(m.content | length) - (_cfm_tag | length)] if _has_cfm else m.content -}}
{{- '<call>' + m.tool_calls[0].function.arguments.q + ',' + m.tool_calls[-1].function.arguments.q + '</call>' -}}
{%- if _has_cfm -%}{{- _cfm_tag -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- else -%}
{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";
        let three_echo = chat(json!({
            "content": "OK",
            "reasoning_content": "plan",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "echo", "arguments": {"q": "one"}}},
                {"id": "c2", "type": "function", "function": {"name": "echo", "arguments": {"q": "two"}}},
                {"id": "c3", "type": "function", "function": {"name": "echo", "arguments": {"q": "three"}}}
            ]
        }));
        let refused = render(args_only_first_last, &three_echo, false, true, None);
        assert!(
            refused
                .as_ref()
                .is_err_and(|e| e.to_string().contains("reasoning_content")),
            "{refused:?}"
        );

        let ten_calls: Vec<Value> = (0..10)
            .map(|i| {
                json!({
                    "id": format!("c{i}"),
                    "type": "function",
                    "function": {"name": format!("f{i}"), "arguments": {}}
                })
            })
            .collect();
        let ten_partial = chat(json!({"content": "OK", "tool_calls": ten_calls}));
        assert_eq!(
            continue_final(first_and_last_names, &ten_partial),
            prompt_then_text(first_and_last_names, &ten_partial, "OK")
        );
    }
}
