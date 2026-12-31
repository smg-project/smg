//! Inkling: messages opened by `<|message_model|>` and closed by `<|end_message|>`, kind given
//! after the opener; a kind said again in a body switches the kind and does not close the message.

use crate::format::{CallSyntax, Emits, Format};

/// The marker between a call's name and its object.
pub const INVOKE_JSON: &str = "<|content_invoke_tool_json|>";

pub fn inkling() -> Format {
    rows(Format::new("inkling")).accepts_written_opener("message")
}

pub(crate) fn rows(format: Format) -> Format {
    format
        .terminal("thinking", "<|content_thinking|>")
        .terminal("text", "<|content_text|>")
        .terminal("end_message", "<|end_message|>")
        .terminal("message", "<|message_model|>")
        .ignores("end_sampling", "<|content_model_end_sampling|>")
        .state("header", Emits::Arguments)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        .state("ended", Emits::Wrapper)
        .transition("header", "thinking", "reasoning")
        .transition("header", "text", "content")
        .transition("header", "end_message", "ended")
        .transition("reasoning", "end_message", "ended")
        .transition("content", "end_message", "ended")
        .transition("ended", "message", "header")
        // The kind said again inside a body is framing, as from the header; the message closes
        // where it did (the tag derivation reads these rows as no close: `Format::is_kind_switch`).
        .transition("content", "text", "content")
        .transition("content", "thinking", "reasoning")
        .transition("reasoning", "thinking", "reasoning")
        .transition("reasoning", "text", "content")
        .calls(CallSyntax::NamedJson(INVOKE_JSON))
        .opens_turn("<|message_model|>")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        adapt::chat,
        engine::Engine,
        event::{Event, Text},
        formats::inkling2,
        testing::{
            arguments_of, bytes, calls, content, drive, dropped, names, reasoning,
            the_same_at_every_cut,
        },
        Declared,
    };

    const PROMPT: &str = "<|message_model|>";

    const OUTPUT: &str = concat!(
        "<|content_thinking|>The user asks about Paris.<|end_message|><|message_model|>",
        "<|content_text|><|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>",
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
    );

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(inkling(), Declared::default()),
            prompt,
            pieces,
        )
    }

    fn malformed_count(events: &[Event]) -> usize {
        events
            .iter()
            .filter(|e| matches!(e, Event::Malformed { .. }))
            .count()
    }

    #[test]
    fn a_recorded_turn_gives_its_thought_its_empty_answer_and_its_call_with_every_byte() {
        let events = run(PROMPT, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(
            events[..4],
            [
                dropped("<|content_thinking|>"),
                Event::ReasoningStart,
                Event::Reasoning(Text::uncounted("The user asks about Paris.")),
                dropped("<|end_message|>"),
            ]
        );
        assert_eq!(reasoning(&events), "The user asks about Paris.");
        assert_eq!(content(&events), "");
        assert_eq!(names(&events), ["get_weather"]);
        assert_eq!(arguments_of(&events, 0), "{\"city\":\"Paris\"}");
        assert_eq!(malformed_count(&events), 0);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn a_turn_opener_generated_without_a_prompt_is_framing() {
        let json = r#"{"value":"<|message_model|><|content_thinking|>"}"#;
        let output = format!("{PROMPT}<|content_text|>{json}<|end_message|>");
        for format in [inkling(), inkling().without_calls()] {
            the_same_at_every_cut(
                |pieces| {
                    let mut engine =
                        Engine::new(format.clone(), Declared::default()).reads_json_answer();
                    let events = drive(&mut engine, "", pieces);
                    assert_eq!(bytes(&events), output);
                    assert_eq!(
                        chat::message(0, &events).message.content.as_deref(),
                        Some(json)
                    );
                    assert_eq!(events[0], dropped(PROMPT));
                    events
                },
                &output,
            );
            assert!(format.unprompted(&output).is_empty());
        }
    }

    #[test]
    fn a_second_opener_is_part_of_an_already_open_header() {
        let header = format!("{PROMPT}<|content_text|>ok<|end_message|>");
        let doubled = format!("{PROMPT}{header}");
        let expected = format!("{PROMPT}ok");
        for (prompt, output) in [(PROMPT, header.as_str()), ("", doubled.as_str())] {
            let events = run(prompt, &[output]);
            assert_eq!(bytes(&events), output);
            assert_eq!(
                chat::message(0, &events).message.content.as_deref(),
                Some(expected.as_str())
            );
        }
    }

    #[test]
    fn an_answer_alone_is_content_between_its_markers() {
        let output = "<|content_text|>Hello!<|end_message|>";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            events[..3],
            [
                dropped("<|content_text|>"),
                Event::Content(Text::uncounted("Hello!")),
                dropped("<|end_message|>"),
            ]
        );
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    #[test]
    fn an_answer_then_two_calls_each_in_its_own_message() {
        let output = concat!(
            "<|content_text|>Let me check.<|end_message|><|message_model|>get_weather",
            "<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}",
            "<|end_message|><|message_model|>get_stock_price<|content_invoke_tool_json|>",
            "{\"name\":\"get_stock_price\",\"args\":{\"ticker\":\"AAPL\"}}<|end_message|>"
        );
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "Let me check.");
        assert_eq!(names(&events), ["get_weather", "get_stock_price"]);
        assert_eq!(arguments_of(&events, 0), "{\"city\":\"Paris\"}");
        assert_eq!(arguments_of(&events, 1), "{\"ticker\":\"AAPL\"}");
        assert!(events.contains(&dropped("get_weather<|content_invoke_tool_json|>")));
        assert_eq!(malformed_count(&events), 0);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 2, .. })
        ));
    }

    #[test]
    fn a_call_cut_across_pieces_streams_its_arguments_as_they_arrive() {
        let pieces = [
            "<|content_text|><|end_message|><|message_mo",
            "del|>get_weather<|content_invoke_",
            "tool_json|>{\"name\":\"get_weather\",\"args\":{\"ci",
            "ty\":\"Paris\"}}<|end_message|>",
        ];
        let events = run(PROMPT, &pieces);
        assert_eq!(bytes(&events), pieces.concat());
        assert_eq!(names(&events), ["get_weather"]);
        assert_eq!(arguments_of(&events, 0), "{\"city\":\"Paris\"}");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn a_stream_cut_inside_a_call_ends_the_call_with_what_arrived() {
        let output = "<|content_text|><|end_message|><|message_model|>get_weather\
                      <|content_invoke_tool_json|>\
                      {\"name\":\"get_weather\",\"args\":{\"city\":\"Pa";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(names(&events), ["get_weather"]);
        assert_eq!(arguments_of(&events, 0), "{\"city\":\"Pa");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    #[test]
    fn the_turns_end_token_is_dropped_wherever_it_stands() {
        let output = "<|content_text|>Hello!<|end_message|><|content_model_end_sampling|>";
        let events = run(PROMPT, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), "Hello!");
        assert!(events.contains(&dropped("<|content_model_end_sampling|>")));
        assert_eq!(malformed_count(&events), 0);
    }

    const RECORDED_THOUGHT_AND_ANSWER: &str = concat!(
        "<|content_thinking|>We need solve math problem. Shop sells pens at 3 for 2 dollars. ",
        "So price per pen = 2/3 dollars. 18 pens cost 18 * 2/3 = 12 dollars. Alternatively ",
        "18/3=6 groups, each 2 dollars => 12. Answer: 12.<|end_message|>",
        "<|message_model|><|content_text|>12<|end_message|>"
    );

    const RECORDED_THOUGHT: &str = concat!(
        "We need solve math problem. Shop sells pens at 3 for 2 dollars. So price per pen = 2/3 ",
        "dollars. 18 pens cost 18 * 2/3 = 12 dollars. Alternatively 18/3=6 groups, each 2 ",
        "dollars => 12. Answer: 12."
    );

    const RECORDED_REWRITE: &str = concat!(
        "<|content_thinking|>The user wants to rewrite \"The meeting was postponed by the ",
        "manager\" in the active voice.\n\nOriginal: The meeting was postponed by the manager.\n",
        "- Subject: The meeting\n- Verb: was postponed (passive)\n- Agent: by the manager\n\n",
        "Active voice: The manager postponed the meeting.\n\nThis is straightforward. I should ",
        "provide the rewritten sentence clearly.<|end_message|><|message_model|>",
        "<|content_text|>The manager postponed the meeting.<|end_message|>"
    );

    /// The engine's grammar wrote the text marker again after the model's own.
    const RECORDED_JSON_ANSWER: &str = concat!(
        "<|content_thinking|>The user asks: \"Give the facts about Tokyo.\" The system ",
        "instruction says: \"Answer with a JSON object with the keys city, country and ",
        "population.\"\n\nSo I need to provide facts about Tokyo, but specifically format the ",
        "answer as a JSON object with keys: city, country, population.\n\nI should include the ",
        "relevant values:\n- city: Tokyo\n- country: Japan\n- population: Approximately 13.9 ",
        "million (for Tokyo proper) or 37 million (for Greater Tokyo Area). Usually \"Tokyo\" ",
        "as a city refers to the prefecture/capital, but the city proper is about 14 million. ",
        "I should provide a clear figure. Let's use ~13.96 million (as of recent estimates) or ",
        "just \"13.9 million\". To be safe and accurate, I can specify the metropolitan area, ",
        "but the key is just population. Let's provide \"13.9 million\" for the city proper, ",
        "or mention both? The instruction is strict: JSON object with those keys. So just ",
        "those three.\n\nLet's construct:\n{\n  \"city\": \"Tokyo\",\n  \"country\": ",
        "\"Japan\",\n  \"population\": \"13.9 million\"\n}\n\nThis satisfies. I will not add ",
        "extra text outside JSON? The instruction says \"Answer with a JSON object...\". ",
        "Usually that means the response should be just the JSON. I will provide just the ",
        "JSON.<|end_message|><|message_model|><|content_text|><|content_text|>{\"city\": ",
        "\"Tokyo\", \"country\": \"Japan\", \"population\": \"13.9 million\"}<|end_message|>",
    );

    fn run_without_tools(pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(inkling().without_calls(), Declared::default()),
            PROMPT,
            pieces,
        )
    }

    fn characters(text: &str) -> Vec<String> {
        text.chars().map(String::from).collect()
    }

    #[test]
    fn without_tools_a_recorded_thought_and_answer_keep_their_framing_out_of_the_content() {
        let events = run_without_tools(&[RECORDED_THOUGHT_AND_ANSWER]);
        assert_eq!(bytes(&events), RECORDED_THOUGHT_AND_ANSWER);
        assert_eq!(reasoning(&events), RECORDED_THOUGHT);
        assert_eq!(content(&events), "12");
        assert_eq!(names(&events), [""; 0]);
        assert_eq!(malformed_count(&events), 0);
        assert!(
            events.contains(&dropped("<|message_model|>"))
                && events.contains(&dropped("<|content_text|>")),
            "{events:?}"
        );
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    #[test]
    fn without_tools_the_recorded_outputs_read_the_same_one_character_at_a_time() {
        for (output, thought_tail, answer) in [
            (RECORDED_THOUGHT_AND_ANSWER, "Answer: 12.", "12"),
            (
                RECORDED_REWRITE,
                "provide the rewritten sentence clearly.",
                "The manager postponed the meeting.",
            ),
        ] {
            let pieces = characters(output);
            let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
            let events = run_without_tools(&pieces);
            assert_eq!(bytes(&events), output);
            assert!(reasoning(&events).ends_with(thought_tail), "{events:?}");
            assert_eq!(content(&events), answer);
            assert_eq!(malformed_count(&events), 0);
        }
    }

    #[test]
    fn without_tools_a_recorded_json_answer_carries_no_message_framing() {
        for pieces in [
            vec![RECORDED_JSON_ANSWER.to_string()],
            characters(RECORDED_JSON_ANSWER),
        ] {
            let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
            let events = run_without_tools(&pieces);
            assert_eq!(bytes(&events), RECORDED_JSON_ANSWER);
            assert!(reasoning(&events).ends_with("I will provide just the JSON."));
            assert_eq!(
                content(&events),
                "{\"city\": \"Tokyo\", \"country\": \"Japan\", \"population\": \"13.9 million\"}"
            );
            assert_eq!(malformed_count(&events), 0);
            assert_eq!(
                events
                    .iter()
                    .filter(|event| **event == dropped("<|content_text|>"))
                    .count(),
                2,
                "{events:?}"
            );
        }
    }

    #[test]
    fn without_tools_a_call_the_model_writes_anyway_is_content_between_dropped_framing() {
        let events = run_without_tools(&[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(reasoning(&events), "The user asks about Paris.");
        assert_eq!(
            content(&events),
            "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}"
        );
        assert_eq!(names(&events), [""; 0]);
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    #[test]
    fn a_text_handed_on_without_its_thought_reads_its_answer_and_calls_as_recorded() {
        let call = |name: &str, args: &str| {
            format!(
                "<|message_model|>{name}<|content_invoke_tool_json|>{{\"name\":\"{name}\",\"args\":{args}}}<|end_message|>"
            )
        };
        let long = "Paris sits on the Seine. ".repeat(20);
        let paris = ("get_weather", "{\"city\":\"Paris\"}");
        let rome = ("get_weather", "{\"city\":\"Rome\"}");
        let turns = [
            (
                "",
                "Let me check.".to_string(),
                vec![("get_weather", "{\"city\":\"Paris\",\"unit\":\"celsius\"}")],
            ),
            ("", format!("{long}Checking now."), vec![paris]),
            (
                "",
                String::new(),
                vec![paris, ("get_stock_price", "{\"ticker\":\"AAPL\"}")],
            ),
            (
                "",
                String::new(),
                vec![paris, rome, ("get_stock_price", "{\"ticker\":\"MSFT\"}")],
            ),
            ("The user asks about Paris.", String::new(), vec![paris]),
        ];
        let malformed = |events: &[Event]| {
            let mut events = events.iter();
            events.any(|event| matches!(event, Event::Malformed { .. }))
        };
        let tables = [
            ("inkling", inkling as fn() -> Format, ""),
            ("inkling2", inkling2, PROMPT),
        ];
        for (table, format, opener) in tables {
            for (thought, answer, asked) in &turns {
                let mut rest = format!("<|content_text|>{answer}<|end_message|>");
                for (name, args) in asked {
                    rest.push_str(&call(name, args));
                }
                let (thinking, closed) = if thought.is_empty() {
                    (String::new(), "")
                } else {
                    let thinking = format!("<|content_thinking|>{thought}");
                    (thinking, "<|end_message|><|message_model|>")
                };
                let output = format!("{opener}{thinking}{closed}{rest}");
                let written = format!("{opener}{closed}{rest}");
                let first = format().without_calls_as_written();
                let prompt = first.unprompted(&output);
                let events = drive(
                    &mut Engine::new(first, Declared::default()),
                    &prompt,
                    &[output.as_str()],
                );
                assert_eq!(reasoning(&events), *thought, "{table}");
                assert!(!malformed(&events), "{table}: {events:?}");
                let handed = content(&events);
                assert_eq!(
                    handed, written,
                    "{table}: every byte but the thought is handed on"
                );
                let second = format().without_reasoning();
                let prompt = second.unprompted(&handed);
                let events = drive(
                    &mut Engine::new(second, Declared::default()),
                    &prompt,
                    &[handed.as_str()],
                );
                assert_eq!(content(&events), *answer, "{table}");
                let read: Vec<(String, String)> = asked
                    .iter()
                    .map(|(name, args)| ((*name).to_string(), (*args).to_string()))
                    .collect();
                assert_eq!(calls(&events), read, "{table}");
                assert!(!malformed(&events), "{table}: {events:?}");
            }
        }
        let again = "<|message_model|><|content_thinking|>one<|message_model|>two<|end_message|>";
        let first = inkling2().without_calls_as_written();
        let prompt = first.unprompted(again);
        let events = drive(
            &mut Engine::new(first, Declared::default()),
            &prompt,
            &[again],
        );
        assert_eq!(reasoning(&events), "onetwo");
        let handed = content(&events);
        let second = inkling2().without_reasoning();
        let prompt = second.unprompted(&handed);
        let events = drive(
            &mut Engine::new(second, Declared::default()),
            &prompt,
            &[handed.as_str()],
        );
        assert!(!malformed(&events), "{events:?}");
        assert_eq!(handed, "<|message_model|><|end_message|>");
        assert_eq!(content(&events), "");
    }

    #[test]
    fn the_table_validates() {
        inkling().validate().expect("a sound table");
    }
}

#[cfg(test)]
mod answer_tests {
    use super::*;
    use crate::{
        engine::Engine,
        event::{DropReason, Event, MalformedReason, Text},
        testing::{bytes, content, drive, reasoning},
        Declared,
    };

    const PROMPT: &str = "<|message_model|>";

    const TRIAGE_THOUGHT: &str = concat!(
        "The user wants me to triage a bug report: \"A typo in the footer: ",
        "Copyrigth.\"\n\nTriage means assessing severity, priority, category, and action ", // codespell:ignore copyrigth
        "needed.\n\nLet's analyze:\n- Issue: Typo in footer text \"Copyrigth\" instead of ", // codespell:ignore copyrigth
        "\"Copyright\"\n- Impact: Very low. Cosmetic/text error. Doesn't break functionality.\n- ",
        "Severity: Trivial/Minor (cosmetic)\n- Priority: Low\n- Category: UI/Text/Copy\n- ",
        "Action: Fix typo, likely quick win.\n\nI should provide a structured triage response ",
        "with:\n- Severity/Impact\n- Priority\n- Category/Component\n- Notes/Recommendation\n- ",
        "Maybe suggested fix\n\nKeep it concise and professional."
    );

    const TRIAGE_JSON: &str = concat!(
        "{\"severity\": \"low\", \"summary\": \"Typo in footer: 'Copyrigth' should be ", // codespell:ignore copyrigth
        "'Copyright'\", \"needs_followup\": true, \"owner\": \"frontend/content\"}"
    );

    const CITY_THOUGHT: &str = concat!(
        "The user asks: \"Give the facts about Nairobi.\" The system instruction says: \"Answer ",
        "with a JSON object with the keys city, country and population.\"\n\nSo I need to ",
        "provide facts about Nairobi, but specifically format the answer as a JSON object with ",
        "keys: city, country, population.\n\nI should include the relevant values:\n- city: ",
        "Nairobi\n- country: Kenya\n- population: approximately 4.4 million (city proper) or 5.3 ",
        "million (metro). I should provide a common figure, maybe ~4.4 million (2023 estimate) ",
        "or ~5.3 million for the greater area. Let's use a standard figure like 4,397,073 (2023 ",
        "census) or approximate 4.4 million. To be safe, I can put \"4.4 million\" or the exact ",
        "number. The instruction just says keys city, country and population. It doesn't specify ",
        "exact format for population value, but JSON should have values. I can use a number or ",
        "string. Let's use a number with approximate: 4397073 or \"approximately 4.4 million\". ",
        "Since it's JSON, maybe string is safer for approximate, but number is fine. Let's ",
        "provide \"4.4 million\" as string, or 4397073. Actually, the user asked \"Give the ",
        "facts about Nairobi.\" The constraint is to answer with a JSON object with those keys. ",
        "I should probably include only those keys? The instruction says \"Answer with a JSON ",
        "object with the keys city, country and population.\" It implies the answer should be ",
        "that JSON object. I will provide exactly that.\n\nLet's choose:\n{\n  \"city\": ",
        "\"Nairobi\",\n  \"country\": \"Kenya\",\n  \"population\": 4397073\n}\n\nOr maybe ",
        "include more context? The instruction is strict: \"Answer with a JSON object with the ",
        "keys city, country and population.\" So I will output just the JSON.\n\nWait, is there ",
        "any hidden instruction? The system message is just that. The user asks for facts. I ",
        "must comply with the format.\n\nI'll provide:\n{\n  \"city\": \"Nairobi\",\n  ",
        "\"country\": \"Kenya\",\n  \"population\": \"4.4 million (approx.)\"\n}\n\nBut to be ",
        "precise, let's use the 2019 census figure: 4,397,073. Actually 2023 might be different. ",
        "Let's use \"approximately 4.4 million\". As a JSON value, string is okay.\n\nI'll ",
        "output:\n{\n  \"city\": \"Nairobi\",\n  \"country\": \"Kenya\",\n  \"population\": ",
        "4397073\n}\n\nThis is clean."
    );

    const CITY_JSON: &str =
        "{\n  \"city\": \"Nairobi\",\n  \"country\": \"Kenya\",\n  \"population\": 4397073\n}";

    const FIRST_THOUGHT: &str = concat!(
        "The user wants me to triage a bug report: \"A typo in the footer: Copyrigth.\"\n\nTriage ", // codespell:ignore copyrigth
        "means assessing severity/priority and categorizing the issue. I should consider:\n- What ",
        "is it? A typo (\"Copyrigth\" instead of \"Copyright\") in the footer.\n- Impact: Very low. ", // codespell:ignore copyrigth
        "Cosmetic/minor. Doesn't affect functionality.\n- Likelihood: Easy fix.\n- Priority: Low/P3 ",
        "or similar.\n- Category: UI/UX, typo, copy error.\n\nI should provide a structured triage ",
        "response: Severity (Low/Minor), Priority (Low), Type (Cosmetic/Typo), Action (Fix in next ",
        "maintenance/release, quick win).\n\nKeep it concise and practical.",
    );

    const SECOND_THOUGHT: &str = concat!(
        "\nThe user asks to \"triage\" a very brief bug report: \"A typo in the footer: Copyrigth.\" ", // codespell:ignore copyrigth
        "I need to assess severity, priority, category, and recommended action.\n\nKey points:\n- ",
        "Issue: Typo (\"Copyrigth\" missing the 't' in \"Copyright\").\n- Location: Footer.\n- Impact: ", // codespell:ignore copyrigth
        "Purely cosmetic / copy error. No functional impact, no security risk, no data loss, minimal ",
        "user confusion.\n- Fix effort: Trivial (single character/string change).\n- Triage classification: ",
        "Low severity, Low priority (or \"trivial/quick win\"). Could be batched with other copy ",
        "fixes.\n\nStructure of answer:\n1. Quick verdict / summary.\n2. Severity / Priority.\n3. ",
        "Category / Tags.\n4. Rationale (why low).\n5. Recommended action (fix, batch, etc.).\n6. ",
        "Maybe ask for clarification if needed (e.g., which site/page, but not strictly necessary).\n",
        "\nI should be direct and use standard triage terms (e.g., P4/Low, Cosmetic, UI Copy).\n\n",
        "Let's draft:\n- Severity: Low / Minor\n- Priority: Low (P3/P4)\n- Type: Cosmetic / Copy ",
        "/ UI\n- Status: Ready for fix / Quick win\n- Notes: One-character typo in footer. No user ",
        "workflow blocked. Suggest fixing in next content pass or as a micro-fix. If this is a legal/copyright ",
        "notice, slightly more important for legal accuracy, but still cosmetic. I can mention that ",
        "if it's a legal notice, it might warrant slightly faster fix for compliance, but generally ",
        "still low.\n\nKeep it short.\n",
    );

    const SECOND_THOUGHT_JSON: &str = concat!(
        "{\"severity\": \"low\", \"summary\": \"Cosmetic typo in footer text ('Copyrigth' → 'Copyright'). ", // codespell:ignore copyrigth
        "No functional impact.\", \"needs_followup\": false, \"owner\": \"UI/Content team\"}",
    );

    fn recorded(thought: &str, json: &str) -> String {
        format!(
            "<|content_thinking|>{thought}<|end_message|><|message_model|><|content_text|>\
             <|content_text|>{json}<|end_message|>"
        )
    }

    fn recorded_with_a_second_thought(
        thought: &str,
        second: &str,
        opener: bool,
        json: &str,
    ) -> String {
        let opener = if opener { "<|content_text|>" } else { "" };
        format!(
            "<|content_thinking|>{thought}<|end_message|><|message_model|><|content_text|>\
             <|content_thinking|>{second}<|end_message|><|message_model|>{opener}{json}\
             <|end_message|>"
        )
    }

    fn dropped_count(events: &[Event], text: &str) -> usize {
        let dropped = Event::Dropped {
            text: Text::uncounted(text),
            why: DropReason::Wrapper,
        };
        events.iter().filter(|event| **event == dropped).count()
    }

    fn chunkings(output: &str) -> [Vec<String>; 2] {
        [
            vec![output.to_string()],
            output.chars().map(String::from).collect(),
        ]
    }

    fn cuts(output: &str) -> Vec<Vec<String>> {
        output
            .char_indices()
            .skip(1)
            .map(|(at, _)| vec![output[..at].to_string(), output[at..].to_string()])
            .collect()
    }

    fn run(format: Format, pieces: &[String]) -> Vec<Event<'static>> {
        let pieces: Vec<&str> = pieces.iter().map(String::as_str).collect();
        drive(
            &mut Engine::new(format, Declared::default()),
            PROMPT,
            &pieces,
        )
    }

    fn malformed<'a>(events: &'a [Event<'_>]) -> Vec<(MalformedReason, &'a str)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } => Some((*why, &*text.text)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_text_marker_written_twice_says_the_answers_kind_again_and_the_answer_reads_bare() {
        for (thought, json) in [(TRIAGE_THOUGHT, TRIAGE_JSON), (CITY_THOUGHT, CITY_JSON)] {
            let output = recorded(thought, json);
            for format in [inkling(), inkling().without_calls()] {
                for pieces in chunkings(&output) {
                    let events = run(format.clone(), &pieces);
                    assert_eq!(bytes(&events), output);
                    assert_eq!(reasoning(&events), thought);
                    assert_eq!(content(&events), json);
                    assert_eq!(malformed(&events), [], "{events:?}");
                    assert_eq!(dropped_count(&events, "<|content_text|>"), 2, "{events:?}");
                    assert!(matches!(
                        events.last(),
                        Some(Event::Finish { tool_calls: 0, .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn a_second_thought_written_in_the_answer_is_a_thought_and_the_answer_reads_bare() {
        for opener in [true, false] {
            let output = recorded_with_a_second_thought(
                FIRST_THOUGHT,
                SECOND_THOUGHT,
                opener,
                SECOND_THOUGHT_JSON,
            );
            for (format, with_calls) in [(inkling(), true), (inkling().without_calls(), false)] {
                for pieces in chunkings(&output) {
                    let events = run(format.clone(), &pieces);
                    assert_eq!(bytes(&events), output);
                    assert_eq!(
                        reasoning(&events),
                        format!("{FIRST_THOUGHT}{SECOND_THOUGHT}")
                    );
                    assert_eq!(
                        events
                            .iter()
                            .filter(|event| matches!(event, Event::ReasoningStart))
                            .count(),
                        2,
                        "two thoughts, each opened: {events:?}"
                    );
                    assert_eq!(dropped_count(&events, "<|content_thinking|>"), 2);
                    assert_eq!(
                        dropped_count(&events, "<|content_text|>"),
                        if opener { 2 } else { 1 }
                    );
                    if opener || !with_calls {
                        assert_eq!(content(&events), SECOND_THOUGHT_JSON);
                        assert_eq!(malformed(&events), [], "{events:?}");
                    } else {
                        assert_eq!(content(&events), "");
                        assert_eq!(
                            malformed(&events),
                            [(MalformedReason::NameWithoutACall, SECOND_THOUGHT_JSON)],
                            "{events:?}"
                        );
                    }
                    assert!(matches!(
                        events.last(),
                        Some(Event::Finish { tool_calls: 0, .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn whitespace_before_a_text_marker_written_again_is_the_templates() {
        let output = "<|content_text|>\n<|content_text|>{}<|end_message|>";
        for pieces in chunkings(output) {
            let events = run(inkling(), &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(content(&events), "{}");
            assert_eq!(malformed(&events), []);
            assert!(
                events.contains(&Event::Dropped {
                    text: Text::uncounted("\n"),
                    why: DropReason::Whitespace,
                }),
                "{events:?}"
            );
        }
    }

    #[test]
    fn a_kind_said_again_after_text_moves_the_body_as_the_familys_parsers_do() {
        let output = "<|content_text|>Hi <|content_thinking|>more<|end_message|><|message_model|>\
                      <|content_text|>there<|end_message|>";
        for pieces in chunkings(output) {
            let events = run(inkling(), &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(content(&events), "Hi there");
            assert_eq!(reasoning(&events), "more");
            assert_eq!(malformed(&events), []);
        }
        let output = "<|content_thinking|>one <|content_thinking|>two<|end_message|>\
                      <|message_model|><|content_text|>Hi<|end_message|>";
        for pieces in chunkings(output) {
            let events = run(inkling(), &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(reasoning(&events), "one two");
            assert_eq!(content(&events), "Hi");
            assert_eq!(malformed(&events), []);
            assert_eq!(dropped_count(&events, "<|content_thinking|>"), 2);
        }
        let output = "<|content_thinking|>plan<|content_text|>{\"a\":1}<|end_message|>";
        for pieces in chunkings(output) {
            let events = run(inkling(), &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(reasoning(&events), "plan");
            assert_eq!(content(&events), "{\"a\":1}");
            assert_eq!(malformed(&events), []);
            assert_eq!(dropped_count(&events, "<|content_text|>"), 1);
        }
        let output = "<|content_text|>Hi <|message_model|>there<|end_message|>";
        for pieces in chunkings(output) {
            let events = run(inkling(), &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(content(&events), "Hi <|message_model|>there");
            assert_eq!(
                malformed(&events),
                [(MalformedReason::MarkerOutOfPlace, "")],
                "{events:?}"
            );
        }
    }

    #[test]
    fn the_answers_marker_inside_a_thought_starts_the_answer_as_the_familys_parsers_read_it() {
        for (thought, json) in [("plan", "{\"a\":1}"), (TRIAGE_THOUGHT, TRIAGE_JSON)] {
            let output =
                format!("<|content_thinking|>{thought}<|content_text|>{json}<|end_message|>");
            for format in [inkling(), inkling().without_calls()] {
                for pieces in chunkings(&output).into_iter().chain(cuts(&output)) {
                    let events = run(format.clone(), &pieces);
                    assert_eq!(bytes(&events), output, "{pieces:?}");
                    assert_eq!(reasoning(&events), thought, "{pieces:?}");
                    assert_eq!(content(&events), json, "{pieces:?}");
                    assert_eq!(malformed(&events), [], "{pieces:?}: {events:?}");
                    assert_eq!(dropped_count(&events, "<|content_text|>"), 1, "{pieces:?}");
                    assert_eq!(dropped_count(&events, "<|content_thinking|>"), 1);
                    assert_eq!(dropped_count(&events, "<|end_message|>"), 1);
                    assert!(matches!(
                        events.last(),
                        Some(Event::Finish { tool_calls: 0, .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn the_kinds_may_repeat_in_any_order_inside_one_message() {
        let output = "<|content_thinking|>one<|content_text|>two<|content_thinking|>three\
                      <|content_text|>four<|end_message|>";
        for format in [inkling(), inkling().without_calls()] {
            for pieces in chunkings(output) {
                let events = run(format.clone(), &pieces);
                assert_eq!(bytes(&events), output);
                assert_eq!(reasoning(&events), "onethree");
                assert_eq!(content(&events), "twofour");
                assert_eq!(malformed(&events), [], "{events:?}");
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(event, Event::ReasoningStart))
                        .count(),
                    2,
                    "{events:?}"
                );
                assert_eq!(dropped_count(&events, "<|content_thinking|>"), 2);
                assert_eq!(dropped_count(&events, "<|content_text|>"), 2);
                assert!(matches!(
                    events.last(),
                    Some(Event::Finish { tool_calls: 0, .. })
                ));
            }
        }
    }

    #[test]
    fn without_the_thought_the_kind_markers_stay_dropped() {
        let recorded = recorded_with_a_second_thought(
            FIRST_THOUGHT,
            SECOND_THOUGHT,
            true,
            SECOND_THOUGHT_JSON,
        );
        let answer_in_the_thought =
            "<|content_thinking|>plan<|content_text|>{\"a\":1}<|end_message|>";
        for (output, text) in [
            (
                recorded.as_str(),
                format!("{FIRST_THOUGHT}{SECOND_THOUGHT}{SECOND_THOUGHT_JSON}"),
            ),
            (answer_in_the_thought, "plan{\"a\":1}".to_string()),
        ] {
            for format in [
                inkling().without_reasoning(),
                inkling().without_calls().without_reasoning(),
            ] {
                for pieces in chunkings(output) {
                    let events = run(format.clone(), &pieces);
                    assert_eq!(bytes(&events), output);
                    assert_eq!(reasoning(&events), "");
                    assert_eq!(content(&events), text);
                    assert_eq!(malformed(&events), [], "{events:?}");
                }
            }
        }
    }

    #[test]
    fn without_tools_a_marker_in_the_header_is_no_marker_out_of_place() {
        let output = "<|message_model|><|content_text|>Hi<|end_message|>";
        for pieces in chunkings(output) {
            let events = run(inkling().without_calls(), &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(malformed(&events), []);
            assert_eq!(
                malformed(&run(inkling(), &pieces)),
                [(MalformedReason::NameWithoutACall, "<|message_model|>")],
                "the table feeds the marker to the call's header"
            );
        }
    }

    #[test]
    fn the_answer_the_tag_leaves_the_model_reads_as_the_bare_answer() {
        let thought =
            format!("<|content_thinking|>{TRIAGE_THOUGHT}<|end_message|><|message_model|>");
        for (output, json) in [
            (
                format!("{thought}<|content_text|>{TRIAGE_JSON}<|end_message|>"),
                TRIAGE_JSON,
            ),
            (
                format!("<|content_text|>{CITY_JSON}<|end_message|>"),
                CITY_JSON,
            ),
        ] {
            for pieces in chunkings(&output) {
                let events = run(inkling(), &pieces);
                assert_eq!(bytes(&events), output);
                assert_eq!(content(&events), json);
                assert_eq!(malformed(&events), []);
                assert!(matches!(
                    events.last(),
                    Some(Event::Finish { tool_calls: 0, .. })
                ));
            }
        }
    }
}

#[cfg(test)]
mod json_answer_tests {
    use super::*;
    use crate::{
        engine::Engine,
        event::{DropReason, Event, FinishReason, Text},
        formats::inkling2,
        testing::{bytes, content, drive, malformed, reasoning, said, the_same_at_every_cut, Said},
        Declared,
    };

    const PROMPT: &str = "<|message_model|>";

    const SPELLINGS: [&str; 6] = [
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        INVOKE_JSON,
    ];

    fn read(format: &Format, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(
            &mut Engine::new(format.clone(), Declared::default()).reads_json_answer(),
            PROMPT,
            pieces,
        )
    }

    fn read_at_every_cut(format: &Format, output: &str) -> Said {
        let events = read(format, &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(malformed(&events), [], "{events:?}");
        the_same_at_every_cut(|pieces| read(format, pieces), output)
    }

    fn tables() -> [Format; 2] {
        [inkling(), inkling().without_calls()]
    }

    #[test]
    fn a_spelling_inside_a_string_of_the_answer_is_the_answers_text() {
        let payload = r#"{"literal":"<|content_thinking|>quoted<|end_message|>"}"#;
        let output = format!("<|content_text|>{payload}<|end_message|>");
        for format in tables() {
            let said = read_at_every_cut(&format, &output);
            assert_eq!(said.content, payload);
            assert_eq!(said.reasoning, "");
            assert_eq!(said.calls, []);
            assert!(matches!(said.finish, Some((FinishReason::Stop, 0))));
        }
    }

    #[test]
    fn without_the_option_the_spellings_move_the_table_as_before() {
        let output = r#"<|content_text|>{"literal":"<|content_thinking|>quoted<|end_message|>"}<|end_message|>"#;
        let events = drive(
            &mut Engine::new(inkling(), Declared::default()),
            PROMPT,
            &[output],
        );
        assert_eq!(bytes(&events), output);
        assert_eq!(content(&events), r#"{"literal":""#);
        assert_eq!(reasoning(&events), "quoted");
    }

    #[test]
    fn every_spelling_survives_as_a_key_and_in_a_value_with_escapes_at_every_cut() {
        for spelling in SPELLINGS {
            let payload = format!(r#"{{"{spelling}":"α\"{spelling}\\\\終"}}"#);
            let output = format!(
                "<|content_thinking|>unmatched quote: \"<|end_message|><|message_model|>\
                 <|content_text|>{payload}<|end_message|><|content_model_end_sampling|>"
            );
            for format in tables() {
                let said = read_at_every_cut(&format, &output);
                assert_eq!(said.reasoning, "unmatched quote: \"", "{spelling}");
                assert_eq!(said.content, payload, "{spelling}");
                assert_eq!(said.calls, [], "{spelling}");
                let events = read(&format, &[&output]);
                assert!(
                    events.contains(&Event::Dropped {
                        text: Text::uncounted("<|content_model_end_sampling|>"),
                        why: DropReason::Wrapper,
                    }),
                    "{spelling}: the end token outside the strings is still dropped: {events:?}"
                );
            }
        }
    }

    #[test]
    fn scalars_lists_and_strings_the_end_leaves_open_read_as_written() {
        for payload in [
            r#"["<|message_model|>","<|end_message|>"]"#,
            r#""<|content_thinking|>""#,
            "42",
            "null",
            "true",
            r#"{"value":"<|content_thinking|>unfinished<|end_mes"#,
            r#"{"value":"escaped quote: \"<|end_message|>"#,
        ] {
            let output = format!("<|content_text|>{payload}");
            for format in tables() {
                let said = read_at_every_cut(&format, &output);
                assert_eq!(said.content, payload, "{payload}");
                assert_eq!(said.reasoning, "", "{payload}");
                assert_eq!(said.calls, [], "{payload}");
            }
        }
    }

    #[test]
    fn a_quoted_call_frame_starts_no_call_and_a_frame_outside_the_strings_does() {
        let quoted = concat!(
            "{\"note\":\"get_weather<|content_invoke_tool_json|>",
            "{\\\"name\\\":\\\"get_weather\\\",\\\"args\\\":{}}<|end_message|>\"}"
        );
        let frame = concat!(
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
        );
        let output = format!("<|content_text|>{quoted}<|end_message|>{frame}");
        let table = inkling();
        let said = read_at_every_cut(&table, &output);
        assert_eq!(said.content, quoted);
        assert_eq!(
            said.calls,
            [(
                "get_weather".to_string(),
                "{\"city\":\"Paris\"}".to_string()
            )]
        );
        assert!(matches!(said.finish, Some((FinishReason::Stop, 1))));
        let said = read_at_every_cut(&inkling().without_calls(), &output);
        assert_eq!(
            said.content,
            format!(
                "{quoted}get_weather<|content_invoke_tool_json|>\
                 {{\"name\":\"get_weather\",\"args\":{{\"city\":\"Paris\"}}}}"
            )
        );
        assert_eq!(said.calls, []);
    }

    #[test]
    fn a_quoted_close_inside_a_calls_arguments_is_the_arguments_text() {
        let answer = "{\"note\":\"<|end_message|>\"}";
        let frame = concat!(
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"\\\"<|end_message|>\"}}<|end_message|>"
        );
        let output = format!("<|content_text|>{answer}<|end_message|>{frame}");
        let whole = read_at_every_cut(&inkling(), &output);
        assert_eq!(whole.content, answer);
        assert_eq!(
            whole.calls,
            [(
                "get_weather".to_string(),
                "{\"city\":\"\\\"<|end_message|>\"}".to_string()
            )]
        );
        assert!(matches!(whole.finish, Some((FinishReason::Stop, 1))));
        let events = drive(
            &mut Engine::new(inkling(), Declared::default()),
            PROMPT,
            &[output.as_str()],
        );
        let alone = said(&events);
        assert_eq!(alone.calls.len(), 1, "{alone:?}");
        assert_ne!(
            alone.calls[0].1, whole.calls[0].1,
            "the table alone ends the call at the quoted close"
        );
    }

    #[test]
    fn reads_json_calls_preserves_quoted_markers_in_calls_without_affecting_prose() {
        let output = concat!(
            "<|content_thinking|>say \"hi<|end_message|>",
            "<|message_model|>lookup<|content_invoke_tool_json|>",
            "{\"name\":\"lookup\",\"args\":{\"q\":\"a<|end_message|>b\"}}<|end_message|>",
            "<|message_model|><|content_text|>say \"bye<|end_message|>"
        );
        let read = |pieces: &[&str]| {
            let mut engine = Engine::new(inkling(), Declared::default()).reads_json_calls();
            drive(&mut engine, PROMPT, pieces)
        };
        let said = the_same_at_every_cut(read, output);
        assert_eq!(said.reasoning, "say \"hi");
        assert_eq!(
            said.calls,
            [(
                "lookup".to_string(),
                "{\"q\":\"a<|end_message|>b\"}".to_string()
            )]
        );
        assert_eq!(said.content, "say \"bye");
        assert!(matches!(said.finish, Some((FinishReason::Stop, 1))));
    }

    #[test]
    fn an_unmatched_quote_in_a_kept_thought_moves_nothing() {
        let frame = concat!(
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}<|end_message|>"
        );
        let output = format!(
            "<|content_thinking|>say \"hi<|end_message|><|message_model|>\
             <|content_text|>{{\"a\":\"<|end_message|>\"}}<|end_message|>{frame}"
        );
        let said = read_at_every_cut(&inkling().without_reasoning(), &output);
        assert_eq!(said.content, "say \"hi{\"a\":\"<|end_message|>\"}");
        assert_eq!(
            said.calls,
            [("get_weather".to_string(), "{\"city\":\"Oslo\"}".to_string())]
        );
        assert!(matches!(said.finish, Some((FinishReason::Stop, 1))));
        let said = read_at_every_cut(&inkling().without_calls().without_reasoning(), &output);
        assert_eq!(
            said.content,
            "say \"hi{\"a\":\"<|end_message|>\"}get_weather<|content_invoke_tool_json|>\
             {\"name\":\"get_weather\",\"args\":{\"city\":\"Oslo\"}}"
        );
        assert_eq!(said.calls, []);
    }

    #[test]
    fn a_stray_quote_after_the_calls_object_reads_as_without_the_option() {
        let output = concat!(
            "<|content_text|>{\"a\":1}<|end_message|>",
            "<|message_model|>get_weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{}} \"<|end_message|>",
            "<|message_model|><|content_text|>after<|end_message|>"
        );
        let events = read(&inkling(), &[output]);
        assert_eq!(bytes(&events), output);
        let with = said(&events);
        let without = said(&drive(
            &mut Engine::new(inkling(), Declared::default()),
            PROMPT,
            &[output],
        ));
        assert_eq!(with, without);
        assert_eq!(with.content, "{\"a\":1}after");
        assert_eq!(with.calls.len(), 1, "{with:?}");
        assert_eq!(
            the_same_at_every_cut(|pieces| read(&inkling(), pieces), output),
            with
        );
    }

    #[test]
    fn a_quote_in_a_malformed_header_moves_nothing() {
        let output = concat!(
            "say \"hi<|end_message|>",
            "<|message_model|><|content_text|>{\"a\":1}<|end_message|>"
        );
        let events = read(&inkling(), &[output]);
        assert_eq!(bytes(&events), output);
        let with = said(&events);
        let without = said(&drive(
            &mut Engine::new(inkling(), Declared::default()),
            PROMPT,
            &[output],
        ));
        assert_eq!(with, without);
        assert_eq!(with.content, "{\"a\":1}");
        assert!(with.calls.is_empty(), "{with:?}");
        assert_eq!(
            the_same_at_every_cut(|pieces| read(&inkling(), pieces), output),
            with
        );
    }

    #[test]
    fn a_quote_in_a_calls_header_that_reaches_its_marker_moves_nothing() {
        let output = concat!(
            "get\"weather<|content_invoke_tool_json|>",
            "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>",
            "<|message_model|><|content_text|>after<|end_message|>"
        );
        let events = read(&inkling(), &[output]);
        assert_eq!(bytes(&events), output);
        let with = said(&events);
        let without = said(&drive(
            &mut Engine::new(inkling(), Declared::default()),
            PROMPT,
            &[output],
        ));
        assert_eq!(with, without);
        assert_eq!(with.content, "after");
        assert_eq!(with.calls.len(), 1, "{with:?}");
        assert_eq!(
            the_same_at_every_cut(|pieces| read(&inkling(), pieces), output),
            with
        );
    }

    #[test]
    fn a_quote_after_a_lists_close_or_where_the_list_should_be_moves_nothing() {
        let table = crate::formats::llama_nemotron();
        let prompt = "<|start_header_id|>assistant<|end_header_id|>\n\n";
        for output in [
            concat!(
                "<TOOLCALL>[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}] \"",
                "</TOOLCALL>after"
            ),
            "<TOOLCALL>say \"hi</TOOLCALL>after",
            "<TOOLCALL>[say \"hi</TOOLCALL>after",
            "<TOOLCALL>[ \"hi</TOOLCALL>after",
            "<TOOLCALL>[\"x\"]</TOOLCALL>after",
            concat!(
                "<TOOLCALL>[{\"name\":\"get_weather\",\"arguments\":{}} junk\" ",
                "{\"name\":\"get_weather\",\"arguments\":{}}]</TOOLCALL>after"
            ),
        ] {
            let under = |pieces: &[&str]| {
                drive(
                    &mut Engine::new(table.clone(), Declared::default()).reads_json_answer(),
                    prompt,
                    pieces,
                )
            };
            let events = under(&[output]);
            assert_eq!(bytes(&events), output);
            let with = said(&events);
            let without = said(&drive(
                &mut Engine::new(table.clone(), Declared::default()),
                prompt,
                &[output],
            ));
            assert_eq!(with, without, "{output}");
            assert_eq!(with.content, "after", "{output}");
            assert_eq!(the_same_at_every_cut(|pieces| under(pieces), output), with);
        }
    }

    #[test]
    fn a_quoted_close_inside_a_list_calls_arguments_is_the_arguments_text() {
        let table = crate::formats::llama_nemotron();
        let prompt = "<|start_header_id|>assistant<|end_header_id|>\n\n";
        let output = concat!(
            "<TOOLCALL>[{\"name\":\"get_weather\",\"arguments\":{\"city\":\"</TOOLCALL>\"}}]",
            "</TOOLCALL>after"
        );
        let under = |pieces: &[&str]| {
            drive(
                &mut Engine::new(table.clone(), Declared::default()).reads_json_answer(),
                prompt,
                pieces,
            )
        };
        let events = under(&[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(malformed(&events), [], "{events:?}");
        let with = said(&events);
        assert_eq!(with.content, "after");
        assert_eq!(
            with.calls,
            [(
                "get_weather".to_string(),
                "{\"city\":\"</TOOLCALL>\"}".to_string()
            )]
        );
        assert_eq!(the_same_at_every_cut(|pieces| under(pieces), output), with);
        let alone = said(&drive(
            &mut Engine::new(table.clone(), Declared::default()),
            prompt,
            &[output],
        ));
        assert_ne!(
            alone, with,
            "the table alone ends the region at the quoted close"
        );
    }

    #[test]
    fn outside_the_strings_the_rows_move_as_before() {
        let output =
            "<|content_text|>\n<|content_text|>{\"a\":\"<|content_text|>\"}<|end_message|>";
        for format in tables() {
            let said = read_at_every_cut(&format, output);
            assert_eq!(said.content, "{\"a\":\"<|content_text|>\"}");
            let events = read(&format, &[output]);
            let dropped = Event::Dropped {
                text: Text::uncounted("<|content_text|>"),
                why: DropReason::Wrapper,
            };
            assert_eq!(
                events.iter().filter(|event| **event == dropped).count(),
                2,
                "{events:?}"
            );
        }
        let output =
            "<|content_text|>{\"a\":1}<|content_thinking|>a thought after all<|end_message|>";
        for format in tables() {
            let said = read_at_every_cut(&format, output);
            assert_eq!(said.content, "{\"a\":1}");
            assert_eq!(said.reasoning, "a thought after all");
        }
    }

    #[test]
    fn a_thought_is_not_json_and_its_quote_moves_nothing() {
        let output = "<|content_thinking|>say \"hi<|content_text|>{\"a\":\"<|end_message|>\"}<|end_message|>";
        for format in tables() {
            let said = read_at_every_cut(&format, output);
            assert_eq!(said.reasoning, "say \"hi");
            assert_eq!(said.content, "{\"a\":\"<|end_message|>\"}");
        }
    }

    #[test]
    fn the_variant_without_the_thought_reads_the_quoted_spellings_too() {
        let output = "<|content_thinking|>plan<|end_message|><|message_model|>\
                      <|content_text|>{\"a\":\"<|content_thinking|>\"}<|end_message|>";
        for format in [
            inkling().without_reasoning(),
            inkling().without_calls().without_reasoning(),
        ] {
            let said = read_at_every_cut(&format, output);
            assert_eq!(said.reasoning, "");
            assert_eq!(said.content, "plan{\"a\":\"<|content_thinking|>\"}");
        }
    }

    #[test]
    fn a_text_handed_on_keeps_a_spelling_quoted_in_a_calls_arguments() {
        let answer = |format: Format, pieces: &[&str]| {
            let prompt = format.unprompted(&pieces.concat());
            drive(
                &mut Engine::new(format, Declared::default()).reads_json_answer(),
                &prompt,
                pieces,
            )
        };
        for (format, opener) in [(inkling as fn() -> Format, ""), (inkling2, PROMPT)] {
            for spelling in SPELLINGS {
                let args = format!("{{\"city\":\"{spelling}Paris\"}}");
                let output = format!(
                    "{opener}<|content_text|>{{}}<|end_message|><|message_model|>get_time{INVOKE_JSON}{{\"name\":\"get_time\",\"args\":{{}}}}<|end_message|><|message_model|>get_weather{INVOKE_JSON}{{\"name\":\"get_weather\",\"args\":{args}}}<|end_message|>"
                );
                let handed = the_same_at_every_cut(
                    |pieces| answer(format().without_calls_as_written(), pieces),
                    &output,
                );
                assert_eq!(handed.reasoning, "", "{spelling}");
                assert_eq!(handed.content, output, "{spelling}");
                let events = answer(format().without_reasoning(), &[&handed.content]);
                let read = said(&events);
                assert_eq!(read.content, "{}", "{spelling}");
                assert_eq!(
                    read.calls,
                    [
                        ("get_time".to_string(), "{}".to_string()),
                        ("get_weather".to_string(), args)
                    ],
                    "{spelling}"
                );
                assert_eq!(malformed(&events), [], "{spelling}: {events:?}");
            }
            let object = "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}";
            for call in [
                format!("get\"weather{INVOKE_JSON}{object}"),
                "say \"hi".to_string(),
                format!("get_weather{INVOKE_JSON}{object} x\"y"),
            ] {
                let output = format!(
                    "{call}<|end_message|>{PROMPT}<|content_thinking|>Hm.<|content_text|>after"
                );
                let table = said(&answer(format(), &[&output]));
                assert_eq!(table.reasoning, "Hm.", "{call}");
                let handed = the_same_at_every_cut(
                    |pieces| answer(format().without_calls_as_written(), pieces),
                    &output,
                );
                assert_eq!(handed.reasoning, table.reasoning, "{call}");
                let read = said(&answer(format().without_reasoning(), &[&handed.content]));
                assert_eq!(
                    (read.content, read.calls),
                    (table.content, table.calls),
                    "{call}"
                );
            }
        }
    }
}
