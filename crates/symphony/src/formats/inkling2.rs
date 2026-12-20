//! Inkling 2: Inkling's messages from a template that opens no turn for the model, so a prompt ends
//! with the last message's close and the model writes `<|message_model|>` itself.

use crate::format::Format;

pub fn inkling2() -> Format {
    super::inkling::rows(Format::new("inkling2"))
        .unopened_turn_starts_in("ended", "<|end_message|>")
        // An opener said again inside a body is framing; without these rows it would be the
        // answer's text, since Inkling's rows read `message` out of `ended` alone.
        .transition("content", "message", "content")
        .transition("reasoning", "message", "reasoning")
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::{json, Value};

    use super::*;
    use crate::{
        engine::Engine,
        event::Event,
        formats::inkling,
        grammar::{GrammarStart, Options},
        ids::CallIds,
        testing::{
            arguments_of, bytes, content, drive, dropped, names, reasoning, said, weather_tools,
        },
        Declared, ForcedCall, OutputPosition,
    };

    const UNOPENED: &str = "<|end_message|>";

    const OUTPUT: &str = concat!(
        "<|message_model|><|content_thinking|>The user asks about Paris.<|end_message|>",
        "<|message_model|><|content_text|><|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>",
        "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
    );

    fn engine(format: Format) -> Engine {
        let ids = CallIds::from_nonce("0123456789abcdef00000000").expect("24 hex");
        Engine::with_call_ids(Arc::new(format), Declared::default(), ids)
    }

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut engine(inkling2()), prompt, pieces)
    }

    fn run_inkling(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut engine(inkling()), prompt, pieces)
    }

    fn malformed_count(events: &[Event]) -> usize {
        events
            .iter()
            .filter(|e| matches!(e, Event::Malformed { .. }))
            .count()
    }

    #[test]
    fn the_table_validates_and_is_inklings_rows() {
        let format = inkling2();
        assert!(format.validate().is_ok());
        assert_eq!(format.name(), "inkling2");
        assert_eq!(format.turn_opener(), Some("<|message_model|>"));
        let terminals: Vec<&str> = format.terminal_texts().collect();
        let inkling = inkling();
        let inklings: Vec<&str> = inkling.terminal_texts().collect();
        assert_eq!(terminals, inklings);
    }

    #[test]
    fn a_turn_the_model_opens_reads_whole_after_a_prompt_that_opens_none() {
        let events = run(UNOPENED, &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(events[0], dropped("<|message_model|>"));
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
    fn the_turn_reads_the_same_at_every_cut() {
        let whole = said(&run(UNOPENED, &[OUTPUT]));
        for at in 1..OUTPUT.len() {
            let cut = said(&run(UNOPENED, &[&OUTPUT[..at], &OUTPUT[at..]]));
            assert_eq!(cut, whole, "cut at {at}");
        }
    }

    #[test]
    fn a_prompt_without_the_opener_or_with_its_last_message_closed_starts_between_the_messages() {
        let whole = said(&run(UNOPENED, &[OUTPUT]));
        assert_eq!(said(&run("Weather in Paris?", &[OUTPUT])), whole);
        let history = concat!(
            "<|message_model|><|content_text|>Earlier.<|end_message|>",
            "Weather in Paris?<|end_message|>"
        );
        assert_eq!(said(&run(history, &[OUTPUT])), whole);
        assert_eq!(bytes(&run("<|message_model|>", &[OUTPUT])), OUTPUT);
    }

    #[test]
    fn a_continued_message_and_an_empty_prompt_read_as_inklings_do() {
        let continued = "<|end_message|><|message_model|><|content_text|>Partly";
        let tail = [" cloudy.<|end_message|>"];
        assert_eq!(run(continued, &tail), run_inkling(continued, &tail));
        assert_eq!(content(&run(continued, &tail)), " cloudy.");
        let after_the_opener = &OUTPUT["<|message_model|>".len()..];
        assert_eq!(
            run("", &[after_the_opener]),
            run_inkling("", &[after_the_opener])
        );
    }

    #[test]
    fn a_generation_prompt_keeps_the_end_alone() {
        let first = "<|message_user|>What is the capital of France?<|end_message|>";
        let later = concat!(
            "<|message_user|>Hi<|end_message|><|message_model|><|content_text|>Hello.",
            "<|end_message|><|message_user|>And the capital of France?<|end_message|>"
        );
        for prompt in [first, later] {
            assert_eq!(inkling2().replay(prompt), UNOPENED, "{prompt:?}");
            assert_eq!(
                run(prompt, &[OUTPUT]),
                run(UNOPENED, &[OUTPUT]),
                "{prompt:?}"
            );
        }
    }

    #[test]
    fn what_a_table_or_its_variant_keeps_replays_as_the_whole_prompt() {
        let table = inkling2();
        let variants = [
            table.clone(),
            table.clone().without_calls(),
            table.clone().without_reasoning(),
            table.clone().without_calls().without_reasoning(),
            table.clone().with_forced_call(ForcedCall::Arguments),
            table.clone().with_forced_call(ForcedCall::List),
            table
                .clone()
                .with_forced_call(ForcedCall::Arguments)
                .without_reasoning(),
            table
                .clone()
                .with_forced_call(ForcedCall::List)
                .without_reasoning(),
        ];
        let prompts = [
            "<|message_user|>Hi<|end_message|>",
            concat!(
                "<|message_user|>Hi<|end_message|><|message_model|><|content_text|>Hello.",
                "<|end_message|><|message_user|>More<|end_message|>"
            ),
            concat!(
                "<|message_user|>Hi<|end_message|><|message_model|><|content_thinking|>Plan",
                "<|end_message|><|message_model|><|content_text|>Hello.<|end_message|>",
                "<|message_user|>More<|end_message|>"
            ),
        ];
        for prompt in prompts {
            for (number, variant) in variants.iter().enumerate() {
                for kept in [variant.replay(prompt), table.replay(prompt)] {
                    assert_eq!(
                        variant.replayed(kept),
                        variant.replayed(prompt),
                        "variant {number}: {kept:?} kept of {prompt:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_continued_thought_goes_on_past_an_opener_said_again_inside_it() {
        let prompt = "<|end_message|><|message_model|><|content_thinking|>Par<|message_model|>is";
        let tail = [" a city.<|end_message|><|message_model|><|content_text|>Yes.<|end_message|>"];
        for (table, events) in [
            ("inkling", run_inkling(prompt, &tail)),
            ("inkling2", run(prompt, &tail)),
        ] {
            assert_eq!(reasoning(&events), " a city.", "{table}: {events:?}");
            assert_eq!(content(&events), "Yes.", "{table}: {events:?}");
            assert!(names(&events).is_empty(), "{table}: {events:?}");
            assert_eq!(malformed_count(&events), 0, "{table}: {events:?}");
        }
        for format in [inkling(), inkling2()] {
            let forced = format.with_forced_call(ForcedCall::Arguments);
            assert_eq!(forced.replay(prompt), &prompt["<|end_message|>".len()..]);
        }
    }

    #[test]
    fn a_continued_answer_goes_on_past_an_opener_said_again_inside_it() {
        let prompt = "<|end_message|><|message_model|><|content_text|>Par<|message_model|>is";
        let tail = [" a city.<|end_message|>"];
        for (table, events) in [
            ("inkling", run_inkling(prompt, &tail)),
            ("inkling2", run(prompt, &tail)),
        ] {
            assert_eq!(content(&events), " a city.", "{table}: {events:?}");
            assert_eq!(malformed_count(&events), 0, "{table}: {events:?}");
        }
    }

    #[test]
    fn a_prompt_that_ends_at_an_opener_said_again_inside_a_thought_is_inside_it() {
        let prompt = "<|end_message|><|message_model|><|content_thinking|>Par<|message_model|>";
        for format in [inkling(), inkling2()] {
            assert_eq!(
                format.output_position(prompt, true),
                OutputPosition::InThought,
                "{}",
                format.name()
            );
        }
    }

    #[test]
    fn a_prompt_past_a_thought_with_an_opener_said_again_inside_it_is_past_the_thought() {
        let prompt = concat!(
            "<|end_message|><|message_model|><|content_thinking|>Pl<|message_model|>an",
            "<|end_message|><|message_model|>"
        );
        for format in [inkling(), inkling2()] {
            assert_eq!(
                format.output_position(prompt, true),
                OutputPosition::AfterThought,
                "{}",
                format.name()
            );
        }
    }

    #[test]
    fn a_quoted_spelling_in_a_json_answer_is_the_answers_text_under_the_option() {
        let answer = concat!(
            "<|message_model|><|content_text|>",
            "{\"note\":\"<|content_thinking|>not a thought<|end_message|>\"}<|end_message|>"
        );
        let mut engine = Engine::new(inkling2(), Declared::default()).reads_json_answer();
        let events = drive(&mut engine, UNOPENED, &[answer]);
        assert_eq!(
            content(&events),
            "{\"note\":\"<|content_thinking|>not a thought<|end_message|>\"}"
        );
        assert_eq!(reasoning(&events), "");
        assert!(names(&events).is_empty());
        assert_eq!(malformed_count(&events), 0);
    }

    fn answer_schema() -> Arc<Value> {
        Arc::new(json!({"type": "object", "properties": {"city": {"type": "string"}}}))
    }

    fn answer_elements(format: &Format, start: GrammarStart) -> Vec<Value> {
        let payload = format
            .answer_grammar_for(&answer_schema(), false, start)
            .expect("an answer tag")
            .payload();
        payload["format"]["elements"]
            .as_array()
            .cloned()
            .expect("a sequence")
    }

    #[test]
    fn the_answer_tag_writes_the_opener_before_the_thought_and_the_marker() {
        let lead = json!({"type": "const_string", "value": "<|message_model|>"});
        let first = answer_elements(&inkling2(), GrammarStart::FirstToken);
        let inklings = answer_elements(&inkling(), GrammarStart::FirstToken);
        assert_eq!(first.len(), inklings.len() + 1);
        assert_eq!(first[0], lead);
        assert_eq!(first[1..], inklings[..]);
        for (i, start) in [
            GrammarStart::Unknown,
            GrammarStart::AfterReasoning,
            GrammarStart::Either,
        ]
        .into_iter()
        .enumerate()
        {
            let ours = answer_elements(&inkling2(), start);
            let theirs = answer_elements(&inkling(), start);
            assert_eq!(ours.len(), theirs.len(), "start {i}");
            assert_eq!(ours[0]["type"], "optional", "start {i}");
            let way = json!({
                "type": "sequence",
                "elements": [lead.clone(), theirs[0]["content"].clone()],
            });
            assert_eq!(ours[0]["content"], way, "start {i}");
            assert_eq!(ours[1..], theirs[1..], "start {i}");
        }
        assert!(inkling2().answer_grammar(&answer_schema(), true).is_none());
    }

    #[test]
    fn the_answer_tags_optional_way_in_reads_as_framing_where_the_engine_consumed_it() {
        let consumed = "<|end_message|><|message_model|><|content_text|>";
        let answer = "{\"city\":\"Paris\"}";
        let plain = format!("<|message_model|><|content_text|>{answer}<|end_message|>");
        let thought = format!(
            "<|message_model|><|content_thinking|>Paris.<|end_message|>\
             <|message_model|><|content_text|>{answer}<|end_message|>"
        );
        let inside = format!(
            "<|message_model|><|content_thinking|>Par<|message_model|>is.<|end_message|>\
             <|message_model|><|content_text|>{answer}<|end_message|>"
        );
        for (output, thinks) in [
            (plain.as_str(), ""),
            (thought.as_str(), "Paris."),
            (inside.as_str(), "Paris."),
        ] {
            for option in [false, true] {
                let whole = std::iter::once(vec![output]);
                let cuts = (1..output.len()).map(|at| vec![&output[..at], &output[at..]]);
                for pieces in whole.chain(cuts) {
                    let mut engine = engine(inkling2());
                    if option {
                        engine = engine.reads_json_answer();
                    }
                    let events = drive(&mut engine, consumed, &pieces);
                    let case = format!("{} piece(s), option {option}", pieces.len());
                    assert_eq!(content(&events), answer, "{case}");
                    assert_eq!(reasoning(&events), thinks, "{case}");
                    assert_eq!(malformed_count(&events), 0, "{case}");
                    assert_eq!(bytes(&events), output, "{case}");
                    assert!(names(&events).is_empty(), "{case}");
                }
            }
        }
    }

    #[test]
    fn the_owed_calls_tag_takes_the_opener_before_inklings_tag() {
        let tools = weather_tools();
        let tag = |format: Format, start| {
            let options = Options {
                at_least_one: true,
                reasoning_open: false,
                thought_closed: false,
                one_call: false,
                start,
            };
            format
                .grammar_for(&tools, options)
                .expect("a calls tag")
                .payload()["format"]
                .clone()
        };
        let lead = json!({"type": "const_string", "value": "<|message_model|>"});
        assert_eq!(
            tag(inkling2(), GrammarStart::FirstToken),
            json!({"type": "sequence", "elements": [lead, tag(inkling(), GrammarStart::FirstToken)]})
        );
        for start in [
            GrammarStart::Unknown,
            GrammarStart::AfterReasoning,
            GrammarStart::Either,
        ] {
            assert_eq!(
                tag(inkling2(), start),
                json!({"type": "sequence", "elements": [
                    {"type": "optional", "content": lead},
                    tag(inkling(), start),
                ]}),
                "{start:?}"
            );
        }
        for (owed, open) in [(false, false), (true, true)] {
            let payload = |format: Format| {
                format
                    .grammar(&tools, owed, open)
                    .expect("a calls tag")
                    .payload()
            };
            assert_eq!(payload(inkling2()), payload(inkling()));
        }
        let events = run(
            UNOPENED,
            &["<|message_model|><|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>\
               <|message_model|><|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Rome\"}}<|end_message|>"],
        );
        assert_eq!(names(&events), ["get_weather", "get_weather"]);
        assert_eq!(malformed_count(&events), 0);
    }
}
