//! MiniMax M3: reasoning between `<mm:think>` and `</mm:think>`, the calls of one turn between
//! `<tool_call>` and `</tool_call>`, each call between `<invoke name="…">` and `</invoke>` as an
//! XML tree of arguments, everything else content, and the separator token `]<]minimax[>[` before
//! every tag, dropped wherever it stands. As recorded for `MiniMaxAI/MiniMax-M3`;
//! `MiniMax-M3.1-Flash` reads with it (the same tokenizer and wire; its template differs only
//! outside the wire, as `docs/tables.md` notes).
//!
//! A JSON answer's whitespace is bounded to runs of thirty-two characters, as the LFM2.5 table's
//! is (`formats/lfm2_5.rs`): held to a schema's JSON, the model can drift into whitespace between
//! two tokens until the budget ends; the bound ends the run and leaves pretty-printing its room.
//! The figure is that table's, not one measured on this model.
//!
//! Notes on this table, and on what it leaves open: `docs/tables.md`.

use crate::{
    format::{CallSyntax, Emits, Format},
    tagged::xml,
};

/// The separator token the template writes before every tag, dropped wherever it stands.
pub const SEPARATOR: &str = "]<]minimax[>[";

/// The MiniMax M3 table. With reasoning separation, closers before substantive content are
/// ignored. Under the default content policy, surrounding whitespace belongs to the answer
/// when text follows, and to the template otherwise. Closers after text or calls stay literal,
/// but for a call block's two closers, `</invoke>` and `</tool_call>`, with the separator right
/// before them: the template's markup outside a block, dropped with the separator, the text
/// around them kept.
pub fn minimax_m3() -> Format {
    Format::new("minimax_m3")
        .terminal("think_open", "<mm:think>")
        .terminal("think_close", "</mm:think>")
        .terminal("calls_open", "<tool_call>")
        .terminal("calls_close", "</tool_call>")
        .terminal("invoke_open", "<invoke name=\"")
        .terminal("invoke_close", xml::INVOKE_CLOSE)
        .ignores("separator", SEPARATOR)
        .state("start", Emits::Content)
        .state("reasoning", Emits::Reasoning)
        .state("content", Emits::Content)
        // A completed call must not reopen the boundary-closer tolerance.
        .state("after_calls", Emits::Content)
        .state("calls", Emits::Wrapper)
        .state("invoke", Emits::Arguments)
        .transition("start", "think_open", "reasoning")
        .transition("start", "think_close", "content")
        .transition("reasoning", "think_close", "content")
        .leading_transition("start", "think_close", "content")
        .leading_transition("content", "think_close", "content")
        .transition("start", "calls_open", "calls")
        .transition("reasoning", "calls_open", "calls")
        .transition("content", "calls_open", "calls")
        .transition("after_calls", "calls_open", "calls")
        .transition("calls", "invoke_open", "invoke")
        .transition("invoke", "invoke_close", "calls")
        .transition("invoke", "invoke_open", "invoke")
        .transition("invoke", "calls_close", "after_calls")
        .transition("calls", "calls_close", "after_calls")
        .drops_closers_behind("separator", &["invoke_close", "calls_close"])
        .calls(CallSyntax::Xml)
        .opens_turn("]~b]ai\n")
        .bounds_answer_whitespace(32)
}

#[cfg(test)]
mod tests {
    use openai_protocol::common::{Function, Tool};
    use serde_json::json as value;

    use super::*;
    use crate::{
        adapt::chat,
        engine::Engine,
        event::{CallEnd, DropReason, Event, MalformedReason},
        input::EngineFinish,
        testing::{
            arguments_of, bytes, content, drive, drive_to, dropped, endings, names, reasoning,
        },
        Declared,
    };

    /// A recorded output, separators and all: an empty thought, one invoke with a string and a
    /// nested object.
    const OUTPUT: &str = concat!(
        "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"ChaDri_change_drink\">",
        "]<]minimax[>[<drink_id>latte]<]minimax[>[</drink_id>]<]minimax[>[<new_preferences>",
        "]<]minimax[>[<size>large]<]minimax[>[</size>]<]minimax[>[<temperature>hot",
        "]<]minimax[>[</temperature>]<]minimax[>[</new_preferences>]<]minimax[>[</invoke>\n",
        "]<]minimax[>[</tool_call>"
    );

    fn tools() -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: "alert".to_string(),
                description: None,
                parameters: Some(value!({"type": "object", "properties": {
                    "name": {"type": "string"},
                    "threshold": {"type": "number"},
                    "count": {"type": "integer"},
                    "enabled": {"type": "boolean"},
                    "recipients": {"type": "array", "items": {"type": "string"}},
                    "points": {"type": "array", "items": {"type": "object", "properties": {
                        "x": {"type": "integer"}, "label": {"type": "string"}}}},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "options": {"type": "object", "properties": {"id": {"type": "string"}}},
                    "orders": {"type": "array", "items": {"type": "object", "properties": {
                        "item": {"type": "string"}, "quantity": {"type": "integer"}}}},
                    "sep": {"type": "string"},
                    "meta": {"type": "object"},
                    "año": {"type": "integer"},
                    "cart": {"type": "object", "properties": {"item": {"type": "string"}}},
                }})),
                strict: None,
                extra: Default::default(),
            },
        }])
    }

    fn run_with(declared: Declared, prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        drive(&mut Engine::new(minimax_m3(), declared), prompt, pieces)
    }

    /// One function with `parameters`, as a request declares it.
    fn declared(name: &str, parameters: serde_json::Value) -> Declared {
        Declared::of(&[Tool {
            tool_type: "function".to_string(),
            function: Function {
                name: name.to_string(),
                description: None,
                parameters: Some(parameters),
                strict: None,
                extra: Default::default(),
            },
        }])
    }

    /// The arguments of the first call, parsed, so a test compares values and not separators.
    fn arguments(events: &[Event]) -> serde_json::Value {
        serde_json::from_str(&arguments_of(events, 0)).expect("the arguments are JSON")
    }

    /// `body` with the template's separator before every tag, as the template writes it.
    fn separated(body: &str) -> String {
        body.replace('<', "]<]minimax[>[<")
    }

    fn run(prompt: &str, pieces: &[&str]) -> Vec<Event<'static>> {
        run_with(Declared::default(), prompt, pieces)
    }

    fn fragments_of<'a>(events: &'a [Event<'_>], call: u32) -> Vec<&'a str> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { index, json, .. } if *index == call => {
                    Some(json.as_ref())
                }
                _ => None,
            })
            .collect()
    }

    fn ends(events: &[Event]) -> usize {
        events
            .iter()
            .filter(|event| matches!(event, Event::ToolCallEnd { .. }))
            .count()
    }

    /// A `get_weather` tool declared with one argument, the city, a string.
    fn get_weather() -> Declared {
        declared(
            "get_weather",
            value!({"type": "object", "properties": {"city": {"type": "string"}}}),
        )
    }

    /// The chat message's content, as the adapter gives the whole response.
    fn shown(events: &[Event]) -> Option<String> {
        chat::message(0, events).message.content
    }

    /// The stream's content deltas, joined.
    fn streamed(events: &[Event]) -> String {
        chat::deltas(0, events)
            .into_iter()
            .filter_map(|choice| choice.delta.content)
            .collect()
    }

    /// The `Malformed` events' bytes with their reasons, in order.
    fn malformed(events: &[Event]) -> Vec<(String, MalformedReason)> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } => Some((text.text.to_string(), *why)),
                _ => None,
            })
            .collect()
    }

    /// `inner` wrapped `times` times in objects under the key `d`.
    fn wrapped(inner: serde_json::Value, times: usize) -> serde_json::Value {
        (0..times).fold(inner, |value, _| value!({ "d": value }))
    }

    /// Prose where the invoke has tags, before its first child or after its last: refused word by
    /// word, each word with the whitespace before it, under one counted `Malformed` event of no
    /// bytes per word, the newline after the tag the syntax read dropped as the template's; the
    /// call keeps the member it read and gets no close, since the syntax refused bytes in it; the
    /// chat message's content and the stream's deltas never carry the words, at every cut and one
    /// character at a time alike, and the refused bytes joined are the model's prose, whole.
    #[test]
    fn text_where_the_syntax_has_tags_keeps_the_models_whitespace_between_its_words() {
        let prose = "please note this and that";
        let dropped = |events: &[Event]| -> Vec<String> {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Dropped {
                        text,
                        why: DropReason::Wrapper,
                    } => Some(text.text.to_string()),
                    _ => None,
                })
                .collect()
        };
        let refused = |events: &[Event]| -> Vec<String> {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Dropped {
                        text,
                        why: DropReason::MalformedCall,
                    } => Some(text.text.to_string()),
                    _ => None,
                })
                .collect()
        };
        for output in [
            "<tool_call>\n<invoke name=\"get_weather\">\nplease note this and that\n<city>Paris</city>\n</invoke>\n</tool_call>",
            "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\nplease note this and that\n</invoke>\n</tool_call>",
        ] {
            let whole = run_with(get_weather(), "", &[output]);
            assert_eq!(bytes(&whole), output);
            assert_eq!(arguments_of(&whole, 0), r#"{"city": "Paris""#, "{output:?}");
            assert_eq!(
                malformed(&whole),
                vec![(String::new(), MalformedReason::TextBetweenTags); 5],
                "{output:?}"
            );
            assert_eq!(
                refused(&whole),
                ["please", " note", " this", " and", " that"],
                "{output:?}"
            );
            assert!(!dropped(&whole).contains(&" ".to_string()), "{output:?}");
            assert_eq!(shown(&whole), None, "{output:?}");
            assert_eq!(streamed(&whole), "", "{output:?}");
            // A word a delta boundary cuts leaves in two pieces: the same bytes refused, joined.
            let joined = |events: &[Event]| -> String {
                for (word, why) in malformed(events) {
                    assert_eq!(why, MalformedReason::TextBetweenTags);
                    assert_eq!(word, "");
                }
                refused(events).concat()
            };
            for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
                let events = run_with(get_weather(), "", &[&output[..cut], &output[cut..]]);
                assert_eq!(bytes(&events), output, "cut at {cut}");
                assert_eq!(joined(&events), prose, "cut at {cut}");
                assert_eq!(shown(&events), None, "cut at {cut}");
                assert_eq!(streamed(&events), "", "cut at {cut}");
            }
            let pieces: Vec<&str> = output
                .char_indices()
                .map(|(at, c)| &output[at..at + c.len_utf8()])
                .collect();
            let events = run_with(get_weather(), "", &pieces);
            assert_eq!(bytes(&events), output);
            assert_eq!(joined(&events), prose);
            assert_eq!(streamed(&events), "");
        }
        // The template's separator inside the prose keeps its place and the words their spaces.
        let output = "<tool_call><invoke name=\"get_weather\">please ]<]minimax[>[note this<city>Paris</city></invoke></tool_call>";
        let events = run_with(get_weather(), "", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(shown(&events), None);
        assert_eq!(refused(&events).concat(), "please note this");
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris""#);
    }

    /// Prose between two invokes, where the block's template only wraps: the chat message's
    /// content and the stream's deltas are the model's words with the spaces between them, whole,
    /// at every cut and one character at a time alike; both invokes are calls, and the newline
    /// after the first invoke's close and the one before the next invoke are the template's.
    #[test]
    fn prose_between_two_invokes_reaches_the_client_as_the_model_wrote_it() {
        let output = concat!(
            "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\n</invoke>\n",
            "and also this one\n",
            "<invoke name=\"get_weather\">\n<city>Rome</city>\n</invoke>\n</tool_call>"
        );
        let prose = "and also this one";
        let whole = run_with(get_weather(), "", &[output]);
        assert_eq!(bytes(&whole), output);
        assert_eq!(names(&whole), ["get_weather", "get_weather"]);
        assert_eq!(arguments_of(&whole, 0), r#"{"city": "Paris"}"#);
        assert_eq!(arguments_of(&whole, 1), r#"{"city": "Rome"}"#);
        let expected: Vec<(String, MalformedReason)> = ["and", " also", " this", " one"]
            .into_iter()
            .map(|word| (word.to_string(), MalformedReason::TextBetweenCalls))
            .collect();
        assert_eq!(malformed(&whole), expected);
        assert_eq!(shown(&whole).as_deref(), Some(prose));
        assert_eq!(streamed(&whole), prose);
        for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
            let events = run_with(get_weather(), "", &[&output[..cut], &output[cut..]]);
            assert_eq!(bytes(&events), output, "cut at {cut}");
            assert_eq!(
                names(&events),
                ["get_weather", "get_weather"],
                "cut at {cut}"
            );
            assert_eq!(shown(&events).as_deref(), Some(prose), "cut at {cut}");
            assert_eq!(streamed(&events), prose, "cut at {cut}");
        }
        let pieces: Vec<&str> = output
            .char_indices()
            .map(|(at, c)| &output[at..at + c.len_utf8()])
            .collect();
        let events = run_with(get_weather(), "", &pieces);
        assert_eq!(bytes(&events), output);
        assert_eq!(shown(&events).as_deref(), Some(prose));
        assert_eq!(streamed(&events), prose);
    }

    #[test]
    fn a_recorded_output_gives_its_call_with_its_nested_object_and_every_byte() {
        let events = run("", &[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert_eq!(names(&events), ["ChaDri_change_drink"]);
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"drink_id": "latte", "new_preferences": {"size": "large", "temperature": "hot"}}"#
        );
        assert_eq!(ends(&events), 1);
        assert_eq!(content(&events), "");
        assert!(!events.iter().any(|e| matches!(e, Event::ReasoningStart)));
        // Every separator is dropped, and the one after `latte` stays in the fragment that holds
        // the value, so the bytes keep their order.
        assert!(events.contains(&dropped(SEPARATOR)));
        let held = format!("<drink_id>latte{SEPARATOR}</drink_id>");
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallArguments { source, .. } if source.text.ends_with(&held)
        )));
    }

    #[test]
    fn leaves_are_typed_by_the_tools_at_every_depth_and_lists_come_from_items() {
        let body = concat!(
            "<name>12</name><threshold>5.0",
            "</threshold><count>007</count><enabled>true</enabled><recipients><item>a@x</item>",
            "<item>b@x</item></recipients><points><item><x>1</x><label>7</label></item></points>",
            "<tags></tags><options></options><extra>12</extra>",
            "<orders><item><item>burgers</item><quantity>5</quantity></item></orders>",
            "<sep> </sep><año>2024</año><meta><deep><item>1</item><item></item></deep></meta>",
        );
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated(body)
        );
        let output = output.as_str();
        let events = run_with(tools(), "", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            arguments_of(&events, 0),
            concat!(
                r#"{"name": "12", "threshold": 5.0, "count": 7, "enabled": true, "#,
                r#""recipients": ["a@x", "b@x"], "points": [{"x": 1, "label": "7"}], "#,
                r#""tags": [], "options": {}, "extra": 12, "#,
                r#""orders": [{"item": "burgers", "quantity": 5}], "sep": " ", "año": 2024, "#,
                r#""meta": {"deep": [1, null]}}"#
            )
        );
        // Without the tools every leaf is inferred, a top-level empty element is an empty string,
        // and an element whose first child is an `<item>` is a list: the order's `<item>` member
        // makes the order a list, in which the member is a leaf and `quantity` a second item.
        let events = run("", &[output]);
        assert_eq!(
            arguments_of(&events, 0),
            concat!(
                r#"{"name": 12, "threshold": 5.0, "count": "007", "enabled": true, "#,
                r#""recipients": ["a@x", "b@x"], "points": [{"x": 1, "label": 7}], "#,
                r#""tags": "", "options": "", "extra": 12, "#,
                r#""orders": [["burgers", 5]], "sep": " ", "año": 2024, "#,
                r#""meta": {"deep": [1, null]}}"#
            )
        );
    }

    #[test]
    fn a_declared_string_streams_as_it_arrives_and_a_separator_inside_keeps_its_place() {
        let pieces = [
            "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Pa",
            "ris",
            SEPARATOR,
            "</name></invoke>\n</tool_call>",
        ];
        let events = run_with(tools(), "", &pieces);
        assert_eq!(bytes(&events), pieces.concat());
        assert_eq!(
            fragments_of(&events, 0),
            [r#"{"name": ""#, "Pa", "ris", "\"", "}"]
        );
        assert!(events.contains(&dropped(SEPARATOR)));
    }

    #[test]
    fn every_chunking_says_the_same_and_accounts_for_every_byte() {
        let whole = run("", &[OUTPUT]);
        let said = (arguments_of(&whole, 0), names(&whole).len(), ends(&whole));
        for cut in 1..OUTPUT.len() {
            if !OUTPUT.is_char_boundary(cut) {
                continue;
            }
            let events = run("", &[&OUTPUT[..cut], &OUTPUT[cut..]]);
            assert_eq!(bytes(&events), OUTPUT, "cut at {cut}");
            assert_eq!(
                (
                    arguments_of(&events, 0),
                    names(&events).len(),
                    ends(&events)
                ),
                said,
                "cut at {cut}"
            );
        }
    }

    /// An element's first text is held while it is whitespace alone. Each piece of it is asked
    /// once whether substance came: the bytes asked are the bytes of that text, however many
    /// deltas bring it.
    #[test]
    fn each_piece_of_an_elements_first_text_is_asked_once_whether_substance_came() {
        use crate::tagged::xml::ASKED;

        let asked: Vec<usize> = [250, 2_000, 16_000]
            .into_iter()
            .map(|deltas| {
                let mut pieces = vec!["</mm:think><tool_call>\n<invoke name=\"alert\"><note>"];
                pieces.resize(1 + deltas, "\n");
                pieces.extend(["x", "</note></invoke>\n</tool_call>"]);
                let whole = pieces.concat();
                let said = arguments_of(&run("", &[whole.as_str()]), 0);
                ASKED.with(|asked| asked.set(0));
                let events = run("", &pieces);
                assert_eq!(arguments_of(&events, 0), said, "{deltas} deltas");
                ASKED.with(|asked| asked.get())
            })
            .collect();
        assert_eq!(
            asked,
            [251, 2_001, 16_001],
            "whitespace a byte a delta, then x"
        );
    }

    /// What the tools declare at an element is asked once, at its opening tag, and kept while
    /// the element is open: a container's first child tag, its opening fragment and an empty
    /// element's close read the kind kept, however the output is cut.
    #[test]
    fn each_elements_declared_kind_is_asked_once() {
        use crate::declared::KINDS_ASKED;

        let output = format!(
            "</mm:think>{}",
            separated(concat!(
                "<tool_call>\n<invoke name=\"alert\"><name>disk</name><points>",
                "<item><x>1</x><label>a</label></item><item><x>2</x><label>b</label></item>",
                "</points><options><id>7</id></options><tags></tags></invoke>\n</tool_call>",
            ))
        );
        let characters: Vec<&str> = output.split_inclusive(|_| true).collect();
        for pieces in [vec![output.as_str()], characters] {
            KINDS_ASKED.with(|asked| asked.set(0));
            let events = run_with(tools(), "", &pieces);
            assert_eq!(
                arguments(&events),
                value!({
                    "name": "disk",
                    "points": [{"x": 1, "label": "a"}, {"x": 2, "label": "b"}],
                    "options": {"id": "7"},
                    "tags": [],
                })
            );
            assert_eq!(
                KINDS_ASKED.with(|asked| asked.get()),
                11,
                "one ask an element: name, points, two items of x and label, options, id, tags \
                 ({} pieces)",
                pieces.len()
            );
        }
    }

    #[test]
    fn the_thought_is_the_models_to_write_or_to_close_empty() {
        let events = run("", &["<mm:think>A plan.</mm:think>Hello."]);
        assert_eq!(reasoning(&events), "A plan.");
        assert_eq!(content(&events), "Hello.");
        assert!(events.contains(&dropped("<mm:think>")));

        let events = run("", &["</mm:think>Hello!"]);
        assert_eq!(content(&events), "Hello!");
        assert!(events.contains(&dropped("</mm:think>")));
        assert!(!events.iter().any(|e| matches!(e, Event::ReasoningStart)));

        // Later in the content both markers are text, and a separator anywhere is dropped.
        let events = run(
            "",
            &["</mm:think>Say <mm:think>x</mm:think>", SEPARATOR, " done"],
        );
        assert_eq!(content(&events), "Say <mm:think>x</mm:think> done");
        assert!(events.contains(&dropped(SEPARATOR)));

        // No marker at all: content.
        let events = run("", &["Hello."]);
        assert_eq!(content(&events), "Hello.");
    }

    /// The legacy parser removes only boundary closers, preserving whitespace and literal
    /// markers after content begins. Whole responses and every streaming cut must agree.
    #[test]
    fn repeated_boundary_closers_preserve_content_at_every_chunk_boundary() {
        for (prompt, output, thought, answer) in [
            ("", "</mm:think></mm:think>答案", "", "答案"),
            ("", " \n</mm:think>\t</mm:think> 答案", "", " \n\t 答案"),
            (
                "",
                "<mm:think>思考</mm:think> </mm:think>\n答案",
                "思考",
                " \n答案",
            ),
            ("", "正文</mm:think>后续", "", "正文</mm:think>后续"),
            ("", "</mm:think></mm:thi", "", "</mm:thi"),
            (
                "",
                "<mm:think>思考</mm:think>正文</mm:think>后续",
                "思考",
                "正文</mm:think>后续",
            ),
            (
                "",
                "</mm:think>Say <mm:think>x</mm:think>",
                "",
                "Say <mm:think>x</mm:think>",
            ),
            (
                "]~b]ai\n<mm:think>",
                "思考</mm:think></mm:think>答案",
                "思考",
                "答案",
            ),
            ("]~b]ai\n</mm:think>", "</mm:think>答案", "", "答案"),
            (
                "]~b]ai\n</mm:think>正文",
                "</mm:think>后续",
                "",
                "</mm:think>后续",
            ),
            // A whitespace-only stay retains the existing empty-content convention.
            ("", "</mm:think> \n</mm:think>\t", "", ""),
        ] {
            let check = |pieces: &[&str]| {
                let events = run(prompt, pieces);
                assert_eq!(bytes(&events), output);
                assert_eq!(reasoning(&events), thought, "{prompt:?}: {pieces:?}");
                assert_eq!(content(&events), answer, "{prompt:?}: {pieces:?}");
                assert_eq!(
                    shown(&events).as_deref(),
                    (!answer.trim().is_empty()).then_some(answer)
                );
                assert_eq!(streamed(&events), answer);
            };
            check(&[output]);
            for (cut, _) in output.char_indices().skip(1) {
                check(&[&output[..cut], &output[cut..]]);
            }
            let chars: Vec<_> = output
                .char_indices()
                .map(|(at, ch)| &output[at..at + ch.len_utf8()])
                .collect();
            check(&chars);
        }
    }

    /// Tool-call tails and requests without reasoning separation preserve literal closers.
    #[test]
    fn boundary_closers_do_not_strip_markers_after_calls_or_without_reasoning() {
        let output = concat!(
            "</mm:think></mm:think><tool_call><invoke name=\"f\"></invoke></tool_call>",
            "</mm:think>正文"
        );
        let events = run("", &[output]);
        assert_eq!(names(&events), ["f"]);
        assert_eq!(content(&events), "</mm:think>正文");
        assert_eq!(bytes(&events), output);

        let output = "</mm:think> <mm:think>思考</mm:think></mm:think>答案";
        let events = drive(
            &mut Engine::new(minimax_m3().without_reasoning(), Declared::default()),
            "",
            &[output],
        );
        assert_eq!(content(&events), output);
        assert_eq!(reasoning(&events), "");
    }

    /// Parser-only rows preserve byte order and literal tails under format policies.
    #[test]
    fn boundary_closers_respect_content_policies_and_structural_tails() {
        for (format, output, answer) in [
            (minimax_m3().framing("content"), " </mm:think> hello", ""),
            (
                minimax_m3().keeps("content"),
                " </mm:think>hello</mm:think>",
                " hello</mm:think>",
            ),
            (minimax_m3().trims("content"), " </mm:think> hello", "hello"),
            (
                minimax_m3().structural_token("</mm:th"),
                "answer</mm:th",
                "answer</mm:th",
            ),
            (minimax_m3().structural_token("</mm:th"), "</mm:th", ""),
            (
                minimax_m3().structural_token("</mm:th"),
                "</mm:think></mm:th",
                "",
            ),
        ] {
            for cut in 0..=output.len() {
                let events = drive(
                    &mut Engine::new(format.clone(), Declared::default()),
                    "",
                    &[&output[..cut], &output[cut..]],
                );
                assert_eq!(bytes(&events), output, "{output:?}: {cut}");
                assert_eq!(content(&events), answer, "{output:?}: {cut}");
            }
        }
    }

    #[test]
    fn the_prompt_decides_where_the_output_starts_from_the_last_turn_opener() {
        let events = run("]~b]ai\n</mm:think>", &["Hello."]);
        assert_eq!(content(&events), "Hello.");
        assert!(!events.iter().any(|e| matches!(e, Event::ReasoningStart)));

        let events = run("]~b]ai\n<mm:think>", &["A plan.</mm:think>Hello."]);
        assert_eq!(events[0], Event::ReasoningStart);
        assert_eq!(reasoning(&events), "A plan.");
        assert_eq!(content(&events), "Hello.");

        // A calls block quoted in the user's turn moves nothing: the replay starts at the last
        // `]~b]ai\n`.
        let prompt = "]~b]user\nWhat does <tool_call>\n<invoke name=\"f\"> mean?[e~[\n]~b]ai\n";
        let events = run(prompt, &["</mm:think>It opens a call."]);
        assert_eq!(content(&events), "It opens a call.");
    }

    #[test]
    fn a_calls_block_inside_the_thought_ends_it_and_a_second_invoke_ends_the_first() {
        let output = concat!(
            "<mm:think>Plan.<tool_call>\n<invoke name=\"f\"><a>x</a><invoke name=\"g\"><b>y</b>",
            "</invoke>\n</tool_call>Done."
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(reasoning(&events), "Plan.");
        assert_eq!(names(&events), ["f", "g"]);
        assert_eq!(arguments_of(&events, 0), r#"{"a": "x"}"#);
        assert_eq!(arguments_of(&events, 1), r#"{"b": "y"}"#);
        assert_eq!(ends(&events), 2);
        assert_eq!(content(&events), "Done.");
    }

    #[test]
    fn the_blocks_close_ends_an_invoke_left_open_and_the_prose_after_it_stays() {
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"f\">]<]minimax[>[<opts>]<]minimax[>[<a>1",
            "]<]minimax[>[</a><b>tex</tool_call>The weather is sunny."
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(names(&events), ["f"]);
        // The block's close is the model's own end of the call: the leaf it found open is
        // written with its text, the object around it and the arguments close, and nothing is
        // refused.
        assert_eq!(arguments(&events), value!({"opts": {"a": 1, "b": "tex"}}));
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheParentsClose)]
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(content(&events), "The weather is sunny.");
        assert!(refused_bytes(&events).is_empty(), "{events:#?}");
    }

    #[test]
    fn a_stream_cut_inside_an_invoke_ends_the_call_with_its_arguments_cut() {
        let output = "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par";
        // The model's own end of output there closes the string and the object, and says so.
        let stopped = run_with(tools(), "", &[output]);
        assert_eq!(bytes(&stopped), output);
        assert_eq!(
            fragments_of(&stopped, 0),
            [r#"{"name": ""#, "Par", "\"", "}"]
        );
        assert!(stopped.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::OpenAtTheStop } if text.text.is_empty()
        )));
        // Cut by the token limit, nothing closes.
        let events = drive_to(
            &mut Engine::new(minimax_m3(), tools()),
            "",
            &[output],
            EngineFinish::Length,
        );
        assert_eq!(bytes(&events), output);
        assert_eq!(fragments_of(&events, 0), [r#"{"name": ""#, "Par"]);
        assert_eq!(ends(&events), 1);
        // The arguments are no whole value and nothing is made up: one `Malformed` event of no
        // bytes says so, right before the call's end.
        let ended = events
            .iter()
            .position(|event| matches!(event, Event::ToolCallEnd { .. }))
            .expect("the call ends");
        assert!(
            matches!(
                &events[ended - 1],
                Event::Malformed { text, why: MalformedReason::UnterminatedRegion }
                    if text.text.is_empty()
            ),
            "{events:#?}"
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, Event::Malformed { .. }))
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event,
            Event::ToolCallEnd { source, .. } if source.text.is_empty()
        )));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    /// A call block's closer the template's separator stands right before, outside a block, is
    /// the template's markup and no text the model meant: dropped in its place with the
    /// separator, the text around it kept, nothing counted malformed. Before a block, after
    /// one, and `</tool_call>` as `</invoke>`. Without the separator right before it a closer is
    /// the answer's text, as before, and so is any other marker; inside the thought a closer is
    /// the thought's text. Read whole, one character at a time and at every two-way cut, each
    /// output says the same.
    #[test]
    fn a_closer_behind_the_separator_outside_a_block_is_dropped_and_the_text_kept() {
        let sep = SEPARATOR;
        let read = |pieces: &[&str]| run_with(get_weather(), "", pieces);
        let call = format!(
            "{sep}<tool_call>\n{sep}<invoke name=\"get_weather\">{sep}<city>Seattle{sep}</city>\
             {sep}</invoke>\n{sep}</tool_call>"
        );
        let seattle = vec![(
            "get_weather".to_string(),
            r#"{"city": "Seattle"}"#.to_string(),
        )];
        // The output around the stray closer, the closer, the content and the calls said.
        for (before, stray, after, said_content, calls) in [
            (
                "</mm:think>Hello ".to_string(),
                "</invoke>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            (
                "</mm:think>Hello ".to_string(),
                "</tool_call>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            // Behind a thought's close held between separators.
            (
                format!("</mm:think>{sep}</mm:think>{sep}{sep}"),
                "</invoke>",
                "world".to_string(),
                "world",
                vec![],
            ),
            // The pair again after a dropped one, behind a run of separators.
            (
                format!("</mm:think>Hello {sep}</invoke>{sep}{sep}"),
                "</invoke>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            // A run of separators before the closer: the last one stands right before it.
            (
                format!("</mm:think>Hello {sep}{sep}"),
                "</invoke>",
                "world".to_string(),
                "Hello world",
                vec![],
            ),
            (
                "</mm:think>Hi ".to_string(),
                "</invoke>",
                call.clone(),
                "Hi ",
                seattle.clone(),
            ),
            (
                format!("</mm:think>{call}"),
                "</invoke>",
                String::new(),
                "",
                seattle.clone(),
            ),
            (
                format!("</mm:think>{call}"),
                "</invoke>",
                format!("{sep}</tool_call> Done."),
                " Done.",
                seattle.clone(),
            ),
        ] {
            let output = format!("{before}{sep}{stray}{after}");
            let said = crate::testing::the_same_at_every_cut(read, &output);
            assert_eq!(said.content, said_content, "{output:?}");
            assert_eq!(said.calls, calls, "{output:?}");
            let events = read(&[&output]);
            assert_eq!(
                bytes(&events),
                output,
                "{output:?}: every byte in one event"
            );
            assert_eq!(malformed(&events), [], "{output:?}: nothing counted");
            // The stray closer leaves as wrapping: one such event more than the same output
            // without it gives.
            let wrapped = |events: &[Event]| {
                events
                    .iter()
                    .filter(|event| {
                        matches!(
                            event,
                            Event::Dropped { text, why: DropReason::Wrapper } if text.text == stray
                        )
                    })
                    .count()
            };
            assert_eq!(
                wrapped(&events),
                wrapped(&read(&[&format!("{before}{sep}{after}")])) + 1,
                "{output:?}: the closer leaves as wrapping"
            );
        }
        // Before any thought's close, the turn's first state is content too.
        let said =
            crate::testing::the_same_at_every_cut(read, &format!("Hello {sep}</invoke>world"));
        assert_eq!(said.content, "Hello world");
        // A request that shows call markup (no tools, `tool_choice: none`) keeps the closer as
        // the model wrote it, and a thought the request made content keeps it as its text.
        for (format, output, said_content) in [
            (
                minimax_m3().without_calls(),
                format!("</mm:think>Hello {sep}</invoke>world"),
                "Hello </invoke>world",
            ),
            (
                minimax_m3().without_reasoning(),
                format!("<mm:think>Plan {sep}</invoke> more</mm:think>Answer"),
                "<mm:think>Plan </invoke> more</mm:think>Answer",
            ),
        ] {
            let read = |pieces: &[&str]| {
                drive(&mut Engine::new(format.clone(), get_weather()), "", pieces)
            };
            let said = crate::testing::the_same_at_every_cut(read, &output);
            assert_eq!(said.content, said_content, "{output:?}");
            assert_eq!(bytes(&read(&[&output])), output, "{output:?}");
        }
        // Without the separator right before it, the closer is the answer's text, counted as a
        // marker out of place; so is the separator with a space between, and a marker that is
        // no closer of the block.
        for (output, said_content) in [
            (
                "</mm:think>Hello </invoke>world".to_string(),
                "Hello </invoke>world",
            ),
            (
                format!("</mm:think>Hello {sep} </invoke>world"),
                "Hello  </invoke>world",
            ),
            (
                format!("</mm:think>Hello {sep}</mm:think>world"),
                "Hello </mm:think>world",
            ),
        ] {
            let said = crate::testing::the_same_at_every_cut(read, &output);
            assert_eq!(said.content, said_content, "{output:?}");
            let events = read(&[&output]);
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::MarkerOutOfPlace)],
                "{output:?}"
            );
        }
        // Inside the thought a closer is the thought's text.
        let thought = format!("<mm:think>Plan {sep}</invoke> more</mm:think>Answer");
        let said = crate::testing::the_same_at_every_cut(read, &thought);
        assert_eq!(said.reasoning, "Plan </invoke> more");
        assert_eq!(said.content, "Answer");
    }

    /// The bytes dropped as a malformed call's, in order.
    fn refused_bytes(events: &[Event]) -> Vec<String> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(text.text.to_string()),
                _ => None,
            })
            .collect()
    }

    /// One `get_weather` invoke for Paris in a block, whole.
    const WHOLE: &str = concat!(
        "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\n</invoke>\n",
        "</tool_call>"
    );
    /// The same block, ended inside the city's value.
    const OPEN: &str = "<tool_call>\n<invoke name=\"get_weather\">\n<city>Par";

    /// Every invoke's end says who ended it. The model ends an invoke with its closing tag,
    /// with the next invoke's opener, with the block's close, or with its own stop once every
    /// element it opened is closed; the model's own stop inside an element finds one open,
    /// whatever the syntax closes for it; the token limit and an abort cut one. Only the invoke
    /// the output's end found open ends as stopped or cut.
    #[test]
    fn an_invokes_end_says_who_ended_it() {
        let read = |output: &str, finish: EngineFinish| {
            drive_to(
                &mut Engine::new(minimax_m3(), get_weather()),
                "",
                &[output],
                finish,
            )
        };
        for finish in [EngineFinish::Stop, EngineFinish::Length] {
            let events = read(WHOLE, finish);
            assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        }
        // The next invoke's opener ends the first, the block's close the second.
        let events = read(
            concat!(
                "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</city>",
                "<invoke name=\"get_weather\"><city>Rome</city></tool_call>"
            ),
            EngineFinish::Stop,
        );
        assert_eq!(
            endings(&events),
            [(0, CallEnd::Closed), (1, CallEnd::Closed)]
        );
        // The model's own stop inside the value: the string and the object are closed for it,
        // which is said as a repair, and the end says that the stop found the invoke open.
        let stopped = read(OPEN, EngineFinish::Stop);
        assert_eq!(endings(&stopped), [(0, CallEnd::Stop)]);
        assert_eq!(arguments_of(&stopped, 0), r#"{"city": "Par"}"#);
        assert_eq!(
            malformed(&stopped),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        // The stop between two elements, every element closed: the model ended the call, and
        // only its closing tag, which carries no argument, is missing.
        let between = read(
            "<tool_call>\n<invoke name=\"get_weather\">\n<city>Paris</city>\n",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&between), [(0, CallEnd::Closed)]);
        assert_eq!(arguments_of(&between, 0), r#"{"city": "Paris"}"#);
        for finish in [EngineFinish::Length, EngineFinish::Abort] {
            let cut = read(OPEN, finish);
            assert_eq!(endings(&cut), [(0, CallEnd::Cut)]);
            assert_eq!(arguments_of(&cut, 0), r#"{"city": "Par"#);
        }
        // The invoke before the one the limit cut closed at its own tag.
        let two = format!(
            "{}\n<invoke name=\"get_weather\">\n<city>Ro",
            WHOLE.trim_end_matches("</tool_call>").trim_end()
        );
        let events = read(&two, EngineFinish::Length);
        assert_eq!(endings(&events), [(0, CallEnd::Closed), (1, CallEnd::Cut)]);
    }

    /// The model's own stop after the last parameter's closing tag ends the call: the
    /// arguments are whole, and only `</invoke></tool_call>`, which carry nothing of them, are
    /// missing. Nothing the stream sent before the stop changes; the stop only adds the call's
    /// end, the separator before the absent close and a stray closing tag, which costs the call
    /// nothing, included. A stop inside a parameter, a container left open, a tag begun or bytes
    /// refused that cost the call still find the call open, and the token limit still cuts it.
    /// Read whole and one character at a time, every output ends its call the same way.
    #[test]
    fn the_models_stop_after_every_parameter_closed_ends_the_call() {
        let sep = SEPARATOR;
        let declared = || {
            declared(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "options": {"type": "object", "properties": {"units": {"type": "string"}}},
                }}),
            )
        };
        let read = |pieces: &[&str], finish: EngineFinish| {
            drive_to(
                &mut Engine::new(minimax_m3(), declared()),
                "",
                pieces,
                finish,
            )
        };
        let block = format!("</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"get_weather\">");
        let whole = format!("{block}{sep}<city>Seattle{sep}</city>{sep}<days>3{sep}</days>");
        for (output, finish, ended, arguments) in [
            // No parameter yet: the model may have stopped before the first.
            (block.clone(), EngineFinish::Stop, CallEnd::Stop, "{}"),
            // Every parameter closed: the stop is the call's end.
            (
                whole.clone(),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                format!("{whole}\n"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            // The separator the template writes before the invoke's close, and a nested object
            // the model closed: the stop is the call's end.
            (
                format!("{whole}{sep}"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                format!("{block}{sep}<options>{sep}<units>metric{sep}</units>{sep}</options>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"options": {"units": "metric"}}"#,
            ),
            // A stray closing tag carries no member, and is refused at no cost to the call.
            (
                format!("{whole}{sep}</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            // Part of a separator is text between tags, refused: no whole call.
            (
                format!("{whole}]<]mini"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle", "days": 3"#,
            ),
            // The container around the last parameter left open: the model did not end it.
            (
                format!("{block}{sep}<options>{sep}<units>metric{sep}</units>"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"options": {"units": "metric"}}"#,
            ),
            // Inside a string: the string closes for it, and the stop found the call open.
            (
                format!("{block}{sep}<city>Seattle"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle"}"#,
            ),
            // A tag begun after the last parameter: the member the model began is lost.
            (
                format!("{whole}{sep}<un"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle", "days": 3"#,
            ),
            // Text the syntax refused: no whole call.
            (
                format!("{whole} and"),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "Seattle", "days": 3"#,
            ),
            // The token limit cuts the call, whole or not.
            (
                whole.clone(),
                EngineFinish::Length,
                CallEnd::Cut,
                r#"{"city": "Seattle", "days": 3"#,
            ),
        ] {
            let events = read(&[&output], finish.clone());
            assert_eq!(bytes(&events), output, "{output:?}");
            assert_eq!(endings(&events), [(0, ended)], "{output:?} {finish:?}");
            assert_eq!(arguments_of(&events, 0), arguments, "{output:?} {finish:?}");
            let characters: Vec<&str> = output
                .char_indices()
                .map(|(at, character)| &output[at..at + character.len_utf8()])
                .collect();
            let streamed = read(&characters, finish.clone());
            assert_eq!(
                (
                    endings(&streamed),
                    arguments_of(&streamed, 0),
                    crate::testing::said(&streamed)
                ),
                (
                    endings(&events),
                    arguments_of(&events, 0),
                    crate::testing::said(&events)
                ),
                "{output:?} {finish:?}: one character at a time reads as whole"
            );
        }
        // The stop that ends the call still says that the closing tag was missing, and the
        // call is delivered as one the model made.
        let events = read(&[&whole], EngineFinish::Stop);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheStop)]
        );
        let choice = chat::message(0, &events);
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
        let calls = choice.message.tool_calls.as_deref().expect("the call");
        assert_eq!(
            calls[0].function.arguments.as_deref(),
            Some(r#"{"city": "Seattle", "days": 3}"#)
        );
    }

    /// The model's stop ends a call whole but for its close only where the call holds every
    /// parameter its function's schema lists as `required`: a stop before one finds the call
    /// open, `Stop`, as a stop before the first parameter does, with the same bytes and the same
    /// arguments. A required name counts only as a parameter of the arguments object, not as a
    /// key inside a value. A schema with no `required` list, or an empty one, and a function no
    /// tool declares, have nothing to miss: the stop ends the call as before. A request that
    /// forces the function changes nothing here, and the invoke's own closing tag ends a call
    /// whatever it holds. Read whole and one character at a time, every output ends its call the
    /// same way.
    #[test]
    fn the_models_stop_ends_a_call_only_with_every_required_parameter_written() {
        let sep = SEPARATOR;
        let parameters = |required: Option<serde_json::Value>| {
            let mut schema = value!({"type": "object", "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "units": {"type": "string"},
                "options": {"type": "object", "properties": {"city": {"type": "string"}}},
            }});
            if let Some(required) = required {
                schema["required"] = required;
            }
            declared("get_weather", schema)
        };
        let required = || parameters(Some(value!(["city", "days"])));
        let read = |declared: Declared, pieces: &[&str]| {
            drive_to(
                &mut Engine::new(minimax_m3(), declared),
                "",
                pieces,
                EngineFinish::Stop,
            )
        };
        let invoke = |name: &str, body: &str| {
            format!("</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"{name}\">{body}")
        };
        let city = format!("{sep}<city>Seattle{sep}</city>");
        let days = format!("{sep}<days>3{sep}</days>");
        let units = format!("{sep}<units>metric{sep}</units>");
        let nested = format!("{sep}<options>{sep}<city>Seattle{sep}</city>{sep}</options>");
        for (declared, output, ended, arguments) in [
            // Every required parameter written, in either order, with an optional one or not.
            (
                required(),
                invoke("get_weather", &format!("{city}{days}")),
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            (
                required(),
                invoke("get_weather", &format!("{days}{units}{city}{sep}")),
                CallEnd::Closed,
                r#"{"days": 3, "units": "metric", "city": "Seattle"}"#,
            ),
            // One required parameter missing: the model may have stopped before it.
            (
                required(),
                invoke("get_weather", &city),
                CallEnd::Stop,
                r#"{"city": "Seattle"}"#,
            ),
            (
                required(),
                invoke("get_weather", &format!("{days}{units}{sep}")),
                CallEnd::Stop,
                r#"{"days": 3, "units": "metric"}"#,
            ),
            // A required name inside a value is no parameter of the call.
            (
                required(),
                invoke("get_weather", &format!("{days}{nested}")),
                CallEnd::Stop,
                r#"{"days": 3, "options": {"city": "Seattle"}}"#,
            ),
            // No `required` list, or an empty one: nothing to miss.
            (
                parameters(None),
                invoke("get_weather", &city),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
            (
                parameters(Some(value!([]))),
                invoke("get_weather", &city),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
            // A function no tool declares has no schema to read: the stop ends it as before.
            (
                required(),
                invoke("get_time", &city),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
            // The request forces the function: the same reading.
            (
                required().forcing("get_weather"),
                invoke("get_weather", &city),
                CallEnd::Stop,
                r#"{"city": "Seattle"}"#,
            ),
            (
                required().forcing("get_weather"),
                invoke("get_weather", &format!("{city}{days}")),
                CallEnd::Closed,
                r#"{"city": "Seattle", "days": 3}"#,
            ),
            // The invoke's own close ends the call, whatever it holds.
            (
                required(),
                invoke("get_weather", &format!("{city}{sep}</invoke>")),
                CallEnd::Closed,
                r#"{"city": "Seattle"}"#,
            ),
        ] {
            let events = read(declared.clone(), &[&output]);
            assert_eq!(bytes(&events), output, "{output:?}");
            assert_eq!(endings(&events), [(0, ended)], "{output:?}");
            assert_eq!(arguments_of(&events, 0), arguments, "{output:?}");
            let characters: Vec<&str> = output
                .char_indices()
                .map(|(at, character)| &output[at..at + character.len_utf8()])
                .collect();
            let streamed = read(declared, &characters);
            assert_eq!(
                (
                    endings(&streamed),
                    arguments_of(&streamed, 0),
                    crate::testing::said(&streamed)
                ),
                (
                    endings(&events),
                    arguments_of(&events, 0),
                    crate::testing::said(&events)
                ),
                "{output:?}: one character at a time reads as whole"
            );
        }
        // A stop before a required parameter differs from one with nothing required only in the
        // end's word: every other event is the same, bytes and arguments alike (the call's id
        // is drawn anew for each read).
        let missing = read(required(), &[&invoke("get_weather", &city)]);
        let unlisted = read(parameters(None), &[&invoke("get_weather", &city)]);
        let without_end = |events: &[Event]| -> Vec<String> {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::ToolCallEnd { .. } => None,
                    Event::ToolCallStart {
                        index,
                        name,
                        source,
                        ..
                    } => Some(format!("start {index} {name} {source:?}")),
                    other => Some(format!("{other:?}")),
                })
                .collect()
        };
        assert_eq!(without_end(&missing), without_end(&unlisted));
        assert_eq!(endings(&missing), [(0, CallEnd::Stop)]);
        assert_eq!(endings(&unlisted), [(0, CallEnd::Closed)]);
    }

    /// A block the syntax could not read ends only the calls it started. Inside an invoke the
    /// model closed, the invoke's end is the model's, whatever the syntax refused of its
    /// bytes; an invoke that named no call has no end at all, at its closing tag or at the
    /// output's end. A function the request did not declare, and a value the invoke's close
    /// found open, are calls the model ended.
    #[test]
    fn a_block_the_syntax_could_not_read_ends_only_the_calls_it_started() {
        let read = |output: &str, finish: EngineFinish| {
            drive_to(
                &mut Engine::new(minimax_m3(), get_weather()),
                "",
                &[output],
                finish,
            )
        };
        // Prose where the invoke has tags.
        let events = read(
            "<tool_call>\n<invoke name=\"get_weather\">\nParis\n</invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(refused_bytes(&events), ["Paris"]);
        assert_eq!(arguments_of(&events, 0), "");
        // An invoke without a name starts no call and ends none.
        let events = read(
            "<tool_call>\n<invoke name=\"\"><city>Paris</city></invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), []);
        assert_eq!(names(&events), [] as [&str; 0]);
        assert!(!refused_bytes(&events).is_empty());
        // An invoke the output ended inside before its name closed: no call, no end, and the
        // bytes refused in the output's last step, cut or stopped.
        let cut = read("<tool_call>\n<invoke name=\"get_wea", EngineFinish::Length);
        assert_eq!(endings(&cut), []);
        assert_eq!(refused_bytes(&cut), ["get_wea"]);
        let stopped = read("<tool_call>\n<invoke name=\"get_wea", EngineFinish::Stop);
        assert_eq!(endings(&stopped), []);
        assert_eq!(refused_bytes(&stopped), ["get_wea"]);
        // Prose in the block where an invoke should be.
        let events = read(
            "<tool_call>\nget_weather Paris\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), []);
        // The function is not one the request declares, and the call goes out.
        let events = read(
            "<tool_call>\n<invoke name=\"other\"><city>Paris</city></invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::UnknownTool)]
        );
        // The invoke's close found the value open, and the value is whole.
        let events = read(
            "<tool_call>\n<invoke name=\"get_weather\"><city>Paris</invoke>\n</tool_call>",
            EngineFinish::Stop,
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
        assert_eq!(arguments_of(&events, 0), r#"{"city": "Paris"}"#);
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::OpenAtTheMarker)]
        );
    }

    #[test]
    fn text_that_is_not_a_tag_is_a_values_text_and_text_between_tags_is_refused() {
        let output = concat!(
            "<tool_call>\n<invoke name=\"f\"><expr>a < b and c > d</expr>junk<n>1</n>",
            "<q>a <b> c</q></invoke>\n</tool_call>"
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        // The word between tags is refused, so the call gets no close after the members it read.
        assert_eq!(
            arguments_of(&events, 0),
            r#"{"expr": "a < b and c > d", "n": 1, "q": "a <b> c""#
        );
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::MalformedCall } if text.text == "junk"
        )));
        assert!(!content(&events).contains("junk"));
    }

    #[test]
    fn a_property_named_item_keeps_its_type_below_an_object() {
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"alert\"><cart><item>123</item></cart>",
            "</invoke>\n</tool_call>"
        );
        let events = run_with(tools(), "", &[output]);
        assert_eq!(arguments_of(&events, 0), r#"{"cart": {"item": "123"}}"#);
    }

    #[test]
    fn a_separator_inside_the_invoke_tag_is_carried_and_never_splits_a_character() {
        // The separator arriving between the name's quote and the `>`, after a multi-byte
        // character: the tail is refused around it, counted once, its bytes in order around the
        // separator's own event, and the call starts (smg #2850, claude[bot]).
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"add\" ñ]<]minimax[>[x><a>1</a></invoke>\n",
            "</tool_call>"
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(names(&events), ["add"]);
        // The tail is refused, so the call gets no close after the member it read.
        assert_eq!(arguments_of(&events, 0), r#"{"a": 1"#);
        let malformed_bytes: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, .. } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(malformed_bytes, [""]);
        let refused_bytes: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect();
        assert_eq!(refused_bytes, [" ñ", "x"]);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, .. } if text.text == "]<]minimax[>["
        )));
    }

    #[test]
    fn only_the_invokes_closing_tag_is_a_started_calls_end() {
        let output = concat!(
            "</mm:think><tool_call>\n<invoke name=\"f\"><a>1</a></invoke>\n",
            "<invoke name=\"g\"><b>2</b><invoke name=\"h\"><c>3</c></tool_call>Done."
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        let ends: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallEnd { source, .. } => Some(&*source.text),
                _ => None,
            })
            .collect();
        assert_eq!(ends, ["</invoke>", "", ""]);
        assert_eq!(
            events
                .iter()
                .filter(|event| **event == dropped("<invoke name=\""))
                .count(),
            3
        );
        assert!(events.contains(&dropped("</tool_call>")));
        assert_eq!(content(&events), "Done.");
        // An invoke that named no call is refused whole with whichever terminal ended it.
        let output = "<tool_call>\n<invoke name=\"</tool_call>";
        let events = run("", &[output]);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::MalformedCall } if text.text.ends_with("</tool_call>")
        )));
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 0, .. })
        ));
    }

    /// The invoke's close inside a streamed string, by its own closing tag, the block's close or
    /// the next invoke: the model ended the call, so the value's bytes are the value whole. The
    /// string is closed, the start of a tag held there its text since no tag followed, under one
    /// `Malformed { OpenAtTheMarker }` event of no bytes right before the closing quote; the
    /// containers above it and the object close, and the arguments read as JSON.
    #[test]
    fn the_invokes_close_inside_a_string_closes_it_there_and_says_so() {
        for (output, value) in [
            (
                "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par</na</invoke>\n</tool_call>",
                "Par</na",
            ),
            ("</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par</tool_call>", "Par"),
            (
                "</mm:think><tool_call>\n<invoke name=\"alert\"><name>Par<invoke name=\"alert\">\
                 </invoke>\n</tool_call>",
                "Par",
            ),
        ] {
            let events = run_with(tools(), "", &[output]);
            assert_eq!(bytes(&events), output, "{output:?}");
            assert_eq!(
                arguments_of(&events, 0),
                format!("{{\"name\": \"{value}\"}}"),
                "{output:?}"
            );
            let at = events
                .iter()
                .position(|event| matches!(event, Event::Malformed { .. }))
                .expect("the one word");
            assert!(
                matches!(
                    &events[at..at + 2],
                    [
                        Event::Malformed { text, why: MalformedReason::OpenAtTheMarker },
                        Event::ToolCallArguments { index: 0, json, .. }
                    ] if text.text.is_empty() && json == "\""
                ),
                "{output:?}: {events:#?}"
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(event, Event::Malformed { .. }))
                    .count(),
                1,
                "{output:?}"
            );
        }
    }

    #[test]
    fn an_invoke_with_no_name_starts_no_call_and_the_next_one_takes_index_zero() {
        let output = concat!(
            "<tool_call>\n<invoke name=\"\"><a>1</a></invoke>\n",
            "<invoke name=\"g\"></invoke>\n</tool_call>"
        );
        let events = run("", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(names(&events), ["g"]);
        assert_eq!(arguments_of(&events, 0), "{}");
        assert!(matches!(
            events.last(),
            Some(Event::Finish { tool_calls: 1, .. })
        ));
    }

    /// The review's probes (smg #2850), each rendered offline by MiniMax M3's template at
    /// f0e1c1e0 from the reference arguments.
    #[test]
    fn a_declared_string_that_starts_with_a_tag_is_its_text() {
        let vue = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"write_file\">",
            "]<]minimax[>[<path>App.vue]<]minimax[>[</path>]<]minimax[>[<content><template>\n",
            "  <div>{{ msg }}</div>\n</template>\n]<]minimax[>[</content>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}});
        let events = run_with(declared("write_file", tools), "", &[vue]);
        assert_eq!(bytes(&events), vue);
        let content = "<template>\n  <div>{{ msg }}</div>\n</template>\n";
        assert_eq!(
            arguments(&events),
            value!({"path": "App.vue", "content": content})
        );
        let html = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"send_email\">",
            "]<]minimax[>[<to>a@b.c]<]minimax[>[</to>]<]minimax[>[<body><p>Hello</p><p>Bye</p>",
            "]<]minimax[>[</body>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "to": {"type": "string"}, "body": {"type": "string"}}});
        let events = run_with(declared("send_email", tools), "", &[html]);
        assert_eq!(
            arguments(&events),
            value!({"to": "a@b.c", "body": "<p>Hello</p><p>Bye</p>"})
        );
    }

    #[test]
    fn without_a_declaration_a_tag_opens_a_child_only_after_the_separator() {
        // The template writes its separator before every tag it writes and never inside a
        // value, so a tag that follows no separator is the value's text.
        let text = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<body><p>Hi</p>]<]minimax[>[</body>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let events = run("", &[text]);
        assert_eq!(arguments(&events), value!({"body": "<p>Hi</p>"}));
        let child = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<body>]<]minimax[>[<p>Hi]<]minimax[>[</p>]<]minimax[>[</body>",
            "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let events = run("", &[child]);
        assert_eq!(arguments(&events), value!({"body": {"p": "Hi"}}));
    }

    #[test]
    fn a_key_is_any_run_of_characters_without_whitespace_or_angle_brackets() {
        let odata = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"list_users\">",
            "]<]minimax[>[<$filter>startswith(name, 'A')]<]minimax[>[</$filter>",
            "]<]minimax[>[<$top>5]<]minimax[>[</$top>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "$filter": {"type": "string"}, "$top": {"type": "integer"}}});
        let events = run_with(declared("list_users", tools), "", &[odata]);
        assert_eq!(bytes(&events), odata);
        assert_eq!(
            arguments(&events),
            value!({"$filter": "startswith(name, 'A')", "$top": 5})
        );
        let mongo = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"find\">",
            "]<]minimax[>[<collection>users]<]minimax[>[</collection>]<]minimax[>[<filter>",
            "]<]minimax[>[<age>]<]minimax[>[<$gt>30]<]minimax[>[</$gt>]<]minimax[>[</age>",
            "]<]minimax[>[</filter>]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
            "collection": {"type": "string"}, "filter": {"type": "object"}}});
        let events = run_with(declared("find", tools), "", &[mongo]);
        assert_eq!(
            arguments(&events),
            value!({"collection": "users", "filter": {"age": {"$gt": 30}}})
        );
    }

    #[test]
    fn an_empty_member_of_an_undeclared_object_is_an_empty_string_and_an_empty_item_null() {
        // The template skips a mapping's `None` member, so an empty element under an object
        // is an empty string; only a list writes `None` as an empty element.
        let member = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<opts>]<]minimax[>[<unit>]<]minimax[>[</unit>]<]minimax[>[<note>x",
            "]<]minimax[>[</note>]<]minimax[>[</opts>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {"opts": {"type": "object"}}});
        let events = run_with(declared("f", tools), "", &[member]);
        assert_eq!(
            arguments(&events),
            value!({"opts": {"unit": "", "note": "x"}})
        );
        let item = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<tags>]<]minimax[>[<item>]<]minimax[>[</item>]<]minimax[>[</tags>",
            "]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let events = run("", &[item]);
        assert_eq!(arguments(&events), value!({"tags": [null]}));
    }

    #[test]
    fn a_leaf_below_a_nullable_list_or_object_keeps_its_declared_type() {
        // Pydantic writes `Optional[List[str]]` as an `anyOf` around the inline array and
        // `Optional[Model]` as an `anyOf` around a `$ref` into `$defs`; the declared types reach
        // the leaves below both, so `1234` under a list of strings stays the string it is (main
        // made it the number).
        let output = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"f\">",
            "]<]minimax[>[<tags>]<]minimax[>[<item>1234]<]minimax[>[</item>]<]minimax[>[</tags>",
            "]<]minimax[>[<meta>]<]minimax[>[<id>7]<]minimax[>[</id>]<]minimax[>[<flag>true",
            "]<]minimax[>[</flag>]<]minimax[>[</meta>]<]minimax[>[</invoke>\n",
            "]<]minimax[>[</tool_call>"
        );
        let tools = value!({"type": "object", "properties": {
        "tags": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
        "meta": {"anyOf": [{"$ref": "#/$defs/Meta"}, {"type": "null"}]}},
        "$defs": {"Meta": {"type": "object", "properties": {
            "id": {"type": "integer"}, "flag": {"type": "string"}}}}});
        let events = run_with(declared("f", tools), "", &[output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(
            arguments(&events),
            value!({"tags": ["1234"], "meta": {"id": 7, "flag": "true"}})
        );
    }

    /// A call whose elements nest past the bound the JSON reader applies to every syntax
    /// (`PartialJson::DEFAULT_MAX_DEPTH` containers, the arguments object counted) is refused
    /// from the element that would cross it: nothing of that member is written, the bytes from
    /// its own tag to the call's end are dropped as a malformed call's behind one counted
    /// `Malformed { InvalidArguments }` of no bytes, and nothing closes after it, since a call
    /// the syntax refused bytes in is no whole call: the containers read stand open, a prefix the
    /// reader takes and no whole value, and every byte is accounted for, whole and at every cut.
    /// Nesting up to the bound reads as before, for an object's members and a list's items alike.
    #[test]
    fn nesting_past_the_json_readers_bound_is_refused_from_the_element_that_crosses_it() {
        use crate::{json::PartialJson, testing::the_same_at_every_cut};
        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        // `levels` elements nested under the arguments object, the innermost a leaf, the
        // template's separator before every tag.
        let chain = |tag: &str, levels: usize| {
            let body = format!(
                "{}1{}",
                format!("<{tag}>").repeat(levels),
                format!("</{tag}>").repeat(levels)
            );
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(&body)
            )
        };
        // `inner` wrapped `times` times: in objects under the key, or in lists.
        let wrapped = |tag: &str, inner: serde_json::Value, times: usize| {
            (0..times).fold(inner, |value, _| {
                if tag == "item" {
                    value!([value])
                } else {
                    value!({ tag: value })
                }
            })
        };
        for tag in ["d", "item"] {
            // A chain of `deepest` elements makes `deepest - 1` containers below the arguments
            // object: as many as the reader takes, nothing refused.
            let within = chain(tag, deepest);
            let events = run("", &[&within]);
            assert_eq!(bytes(&events), within, "{tag}");
            assert_eq!(names(&events), ["alert"], "{tag}");
            let json = arguments_of(&events, 0);
            assert!(
                PartialJson::default().parse(&json, false).is_ok(),
                "{tag}: {json}"
            );
            assert_eq!(
                arguments(&events),
                value!({ tag: wrapped(tag, value!(1), deepest - 1) }),
                "{tag}"
            );
            assert!(malformed(&events).is_empty(), "{tag}: {events:?}");

            // One element more: the element below the deepest container would make it the
            // container past the bound, and is refused from its own tag to the call's end; no
            // container closes after it, the call being no whole call.
            let past = chain(tag, deepest + 1);
            let events = run("", &[&past]);
            assert_eq!(bytes(&events), past, "{tag}");
            assert_eq!(names(&events), ["alert"], "{tag}");
            let json = arguments_of(&events, 0);
            assert!(
                PartialJson::default().parse(&json, false).is_ok(),
                "{tag}: a prefix the parser takes: {json}"
            );
            let open = if tag == "item" {
                format!("{{\"item\": [{}", "[".repeat(deepest - 2))
            } else {
                format!("{{{}", "\"d\": {".repeat(deepest - 1))
            };
            assert_eq!(
                json, open,
                "{tag}: the containers read stand open, the member that crossed the bound is not written"
            );
            assert!(
                serde_json::from_str::<serde_json::Value>(&json).is_err(),
                "{tag}: {json} reads as a whole value"
            );
            // Counted once, with no bytes of its own; the bytes from the tag of the element
            // that would cross the bound (the `deepest`-th) to the last closing tag are
            // dropped as the call's, the separators among them as the wrapper's.
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::InvalidArguments)],
                "{tag}"
            );
            let tail = format!(
                "{}1{}",
                format!("<{tag}>").repeat(2),
                format!("</{tag}>").repeat(deepest + 1)
            );
            assert_eq!(refused(&events), tail, "{tag}");
            assert_eq!(content(&events), "", "{tag}");
            assert_eq!(ends(&events), 1, "{tag}");
            // The same at every cut.
            the_same_at_every_cut(|pieces| run("", pieces), &past);
        }
    }

    /// A leaf's own JSON counts toward the same bound: a list under the deepest container the
    /// reader takes would be the container past it, and is refused from the leaf's own tag to
    /// the call's end, exactly as a tag there would be; one level up it is read.
    #[test]
    fn a_leafs_own_nesting_counts_toward_the_bound() {
        use crate::{json::PartialJson, testing::the_same_at_every_cut};
        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let chain = |levels: usize, leaf: &str| {
            let body = format!("{}{leaf}{}", "<d>".repeat(levels), "</d>".repeat(levels));
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(&body)
            )
        };
        // `deepest - 1` elements: `deepest - 2` containers below the arguments object and a
        // leaf; its list is the last container the reader takes.
        let within = chain(deepest - 1, "[1]");
        let events = run("", &[&within]);
        assert_eq!(bytes(&events), within);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!([1]), deepest - 2) })
        );
        assert!(malformed(&events).is_empty(), "{events:?}");

        // One element more: the leaf's list would be the container past the bound; the leaf is
        // refused from its own tag, and no container closes after it.
        let past = chain(deepest, "[1]");
        let events = run("", &[&past]);
        assert_eq!(bytes(&events), past);
        assert_eq!(names(&events), ["alert"]);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            json,
            format!("{{{}", "\"d\": {".repeat(deepest - 1)),
            "the containers read stand open, the leaf that crossed the bound is not written"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&json).is_err(),
            "{json} reads as a whole value"
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::InvalidArguments)]
        );
        assert_eq!(
            refused(&events),
            format!("<d>[1]{}", "</d>".repeat(deepest))
        );
        assert_eq!(content(&events), "");
        assert_eq!(ends(&events), 1);
        the_same_at_every_cut(|pieces| run("", pieces), &past);

        // The same leaf at the same depth as a scalar is read: only a container uses the depth.
        let scalar = chain(deepest, "1");
        let events = run("", &[&scalar]);
        assert!(malformed(&events).is_empty(), "{events:?}");
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!(1), deepest - 1) })
        );
    }

    /// An empty element the tool declares a container is written as `[]` or `{}`: at the bound
    /// that would be the container past it, so the element is refused from its own tag as a
    /// leaf there would be; one level up it is written.
    #[test]
    fn an_empty_element_declared_a_container_at_the_bound_is_refused() {
        use crate::json::PartialJson;
        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        // `levels` nested `<d>` elements, the innermost empty; the tool declares an object at
        // every level but the innermost, an array there.
        let output = |levels: usize| {
            let body = format!("{}{}", "<d>".repeat(levels), "</d>".repeat(levels));
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(&body)
            )
        };
        let schema = |levels: usize| {
            let innermost = value!({"type": "array", "items": {"type": "integer"}});
            let nested = (1..levels).fold(
                innermost,
                |schema, _| value!({"type": "object", "properties": {"d": schema}}),
            );
            declared(
                "alert",
                value!({"type": "object", "properties": {"d": nested}}),
            )
        };
        // `deepest - 1` elements: the empty array is the last container the reader takes.
        let within = output(deepest - 1);
        let events = run_with(schema(deepest - 1), "", &[&within]);
        assert_eq!(bytes(&events), within);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!([]), deepest - 2) })
        );
        assert!(malformed(&events).is_empty(), "{events:?}");

        // One element more: the empty array would be the container past the bound.
        let past = output(deepest);
        let events = run_with(schema(deepest), "", &[&past]);
        assert_eq!(bytes(&events), past);
        assert_eq!(names(&events), ["alert"]);
        let json = arguments_of(&events, 0);
        assert!(PartialJson::default().parse(&json, false).is_ok(), "{json}");
        assert_eq!(
            json,
            format!("{{{}", "\"d\": {".repeat(deepest - 1)),
            "the containers read stand open, the element that crossed the bound is not written"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&json).is_err(),
            "{json} reads as a whole value"
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::InvalidArguments)]
        );
        assert_eq!(refused(&events), format!("<d>{}", "</d>".repeat(deepest)));
        assert_eq!(content(&events), "");
        assert_eq!(ends(&events), 1);
    }

    /// A refused run inside an invoke that read an element before it and one after it: the
    /// members stand as the call's fragments, and nothing is made up for the call's close at
    /// `</invoke>`, so the arguments are a strict JSON prefix and no whole value (a client that
    /// reads them as JSON is told the call failed, where it read a closed object with the word
    /// missing before); the word is counted and never content; whole, one character at a time
    /// and at every cut. The stop makes nothing up for such a call either, nor for a leaf it
    /// found held for its close, so it announces no close; a call read whole announces its close.
    #[test]
    fn a_call_the_syntax_refused_bytes_inside_keeps_its_members_and_gets_no_close() {
        use crate::{json::Prefix, testing::the_same_at_every_cut};
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated("<name>x</name>junk<count>3</count>")
        );
        let read = |pieces: &[&str]| run_with(tools(), "", pieces);
        let said = the_same_at_every_cut(|pieces| read(pieces), &output);
        assert_eq!(
            said.calls,
            [(
                "alert".to_string(),
                r#"{"name": "x", "count": 3"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&output]);
        assert_eq!(bytes(&events), output);
        let written = arguments_of(&events, 0);
        assert!(
            Prefix::default().feed(&written).is_none(),
            "{written:?} is no prefix the crate's JSON judge takes"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&written).is_err(),
            "{written:?} reads as a whole value"
        );
        assert_eq!(
            malformed(&events),
            [(String::new(), MalformedReason::TextBetweenTags)]
        );
        assert_eq!(refused(&events), "junk");
        assert_eq!(ends(&events), 1);
        // The same invoke read whole closes its object.
        let clean = output.replace("junk", "");
        let events = read(&[&clean]);
        assert_eq!(arguments(&events), value!({"name": "x", "count": 3}));

        // The stop: a leaf held for its close or a word the syntax refused leaves the call no
        // whole call, so nothing closes and the stop announces no close.
        for output in [
            "</mm:think><tool_call>\n<invoke name=\"alert\"><count>3",
            "</mm:think><tool_call>\n<invoke name=\"alert\"><name>x</name>junk",
        ] {
            let stopped = run_with(tools(), "", &[output]);
            assert_eq!(bytes(&stopped), output);
            assert!(
                !stopped.iter().any(|event| matches!(
                    event,
                    Event::Malformed {
                        why: MalformedReason::OpenAtTheStop,
                        ..
                    }
                )),
                "{output:?}: {stopped:?}"
            );
            let written = arguments_of(&stopped, 0);
            assert!(
                serde_json::from_str::<serde_json::Value>(&written).is_err(),
                "{output:?}: {written:?} reads as a whole value"
            );
        }
        let whole = run_with(
            tools(),
            "",
            &["</mm:think><tool_call>\n<invoke name=\"alert\"><count>3</count>"],
        );
        assert_eq!(arguments(&whole), value!({"count": 3}));
        assert!(whole.iter().any(|event| matches!(
            event,
            Event::Malformed {
                why: MalformedReason::OpenAtTheStop,
                ..
            }
        )));
    }

    /// The reasons of the `Malformed` events of no bytes, in order: the refusals counted.
    fn reported(events: &[Event]) -> Vec<MalformedReason> {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Malformed { text, why } if text.text.is_empty() => Some(*why),
                _ => None,
            })
            .collect()
    }

    /// The bytes refused as a malformed call's, concatenated.
    fn refused(events: &[Event]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                Event::Dropped {
                    text,
                    why: DropReason::MalformedCall,
                } => Some(&*text.text),
                _ => None,
            })
            .collect()
    }

    /// A stray closing tag between elements, one that names nothing open, is ignored: counted
    /// by one `Malformed { StrayClosingTag }` event of no bytes, its bytes refused, and it
    /// costs the call nothing, since it carries no member the client could lose, so the call
    /// closes whole. A tag the invoke's end cut short between elements is a member the
    /// model had begun: refused as cut short, the call gets no close, and the stop announces
    /// none for it.
    #[test]
    fn a_stray_close_between_elements_costs_the_call_nothing_and_a_cut_tag_its_close() {
        use crate::testing::the_same_at_every_cut;
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated("<name>x</name></count><count>3</count>")
        );
        let read = |pieces: &[&str]| run_with(tools(), "", pieces);
        let said = the_same_at_every_cut(|pieces| read(pieces), &output);
        assert_eq!(
            said.calls,
            [(
                "alert".to_string(),
                r#"{"name": "x", "count": 3}"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(arguments(&events), value!({"name": "x", "count": 3}));
        assert_eq!(reported(&events), [MalformedReason::StrayClosingTag]);
        assert_eq!(refused(&events), "</count>");
        assert_eq!(ends(&events), 1);

        let cut = "</mm:think><tool_call>\n<invoke name=\"alert\"><name>x</name>\n<cou</invoke>\n</tool_call>";
        let events = read(&[cut]);
        assert_eq!(bytes(&events), cut);
        assert_eq!(arguments_of(&events, 0), r#"{"name": "x""#);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
        assert_eq!(refused(&events), "<cou");
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Dropped { text, why: DropReason::Wrapper } if &*text.text == "\n"
        )));
        assert_eq!(ends(&events), 1);
        let at_the_stop = "</mm:think><tool_call>\n<invoke name=\"alert\"><name>x</name>\n<cou";
        let events = read(&[at_the_stop]);
        assert_eq!(bytes(&events), at_the_stop);
        assert_eq!(arguments_of(&events, 0), r#"{"name": "x""#);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
        assert_eq!(refused(&events), "<cou");
    }

    /// The tag of a parameter the tool declares beside a string the model left open ends that
    /// string, when the template's separator stands right before it: the template never writes the
    /// separator inside a value, so the tag is the next parameter's, and its closing tag never came
    /// for the string. Decided at the tag: the string's bytes already streamed stand, the string
    /// closes with no bytes of its own, and the tag opens the next parameter, its bytes carried
    /// with it, so the value is kept where it was lost. One `Malformed { OpenAtASiblingsTag }`
    /// event of no bytes says so, and the call is whole. The same holds in an object nested in the
    /// arguments, in an object that is a list's item, and for a nullable string. A tag that names
    /// nothing declared there, a tag with no separator before it, a string with no text yet and a
    /// string that is a list's item keep the tag as the string's text, as before. A sibling the
    /// call's end finds begun and empty reads as after a string the model closed: refused at the
    /// stop, closed empty by the invoke's close. Read whole, one character at a time and at every
    /// two-way cut, each output says the same.
    #[test]
    fn a_declared_parameters_tag_ends_a_string_left_open_before_it() {
        let sep = SEPARATOR;
        let declared = || {
            declared(
                "write_file",
                value!({"type": "object", "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "o": {"type": "object", "properties": {
                        "k": {"type": "string"}, "q": {"type": "integer"}}},
                    "note": {"type": ["string", "null"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "days": {"type": "array", "items": {"type": "object", "properties": {
                        "name": {"type": "string"}, "count": {"type": "integer"}}}},
                }}),
            )
        };
        let read = |pieces: &[&str]| run_with(declared(), "", pieces);
        let call = |body: &str| {
            format!(
                "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"write_file\">{body}{sep}</invoke>\n\
                 {sep}</tool_call>"
            )
        };
        for (body, expected, ended_at_a_sibling) in [
            (
                format!("{sep}<path>a.txt{sep}<content>hi{sep}</content>"),
                value!({"path": "a.txt", "content": "hi"}),
                true,
            ),
            (
                format!("{sep}<o>{sep}<k>v{sep}<q>3{sep}</q>{sep}</o>"),
                value!({"o": {"k": "v", "q": 3}}),
                true,
            ),
            // In an object that is a list's item, the sibling is found through the list.
            (
                format!(
                    "{sep}<days>{sep}<item>{sep}<name>Mon{sep}<count>3{sep}</count>{sep}</item>\
                     {sep}</days>"
                ),
                value!({"days": [{"name": "Mon", "count": 3}]}),
                true,
            ),
            // A nullable string is ended the same way, as text or as the null it spells.
            (
                format!("{sep}<note>nu{sep}<path>p{sep}</path>"),
                value!({"note": "nu", "path": "p"}),
                true,
            ),
            (
                format!("{sep}<note>null{sep}<path>p{sep}</path>"),
                value!({"note": null, "path": "p"}),
                true,
            ),
            // A string that is a list's item has no siblings: any tag in it is its text.
            (
                format!("{sep}<tags>{sep}<item>a{sep}<b>c{sep}</item>{sep}</tags>"),
                value!({"tags": ["a<b>c"]}),
                false,
            ),
            // A tag that names nothing declared beside the string is its text.
            (
                format!("{sep}<path>a {sep}<br> b{sep}</path>"),
                value!({"path": "a <br> b"}),
                false,
            ),
            // So is a declared parameter's tag with no separator before it.
            (
                format!("{sep}<path>a<content>hi</content>{sep}</path>"),
                value!({"path": "a<content>hi</content>"}),
                false,
            ),
            // And a tag in a string with no text yet.
            (
                format!("{sep}<path>{sep}<content>hi{sep}</content>{sep}</path>"),
                value!({"path": "<content>hi</content>"}),
                false,
            ),
        ] {
            let output = call(&body);
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{body}: every byte in one event");
            assert_eq!(
                said.calls,
                [("write_file".to_string(), arguments_of(&events, 0))],
                "{body}"
            );
            assert_eq!(arguments(&events), expected, "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
            let read_at_a_sibling =
                malformed(&events) == [(String::new(), MalformedReason::OpenAtASiblingsTag)];
            assert_eq!(read_at_a_sibling, ended_at_a_sibling, "{body}: {events:?}");
        }
        // A sibling's tag the call's end finds with nothing after it reads as it does where the
        // model closed the string itself: at the stop the begun parameter is refused as a tag
        // cut short and the call gets no close; at the invoke's close the parameter is closed
        // empty, as the parent's close closes any element left open.
        let head = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"write_file\">{sep}<path>a.txt"
        );
        for (end, arguments) in [
            (String::new(), r#"{"path": "a.txt""#),
            (
                format!("{sep}</invoke>\n{sep}</tool_call>"),
                r#"{"path": "a.txt", "content": ""}"#,
            ),
        ] {
            let output = format!("{head}{sep}<content>{end}");
            let closed = format!("{head}{sep}</path>{sep}<content>{end}");
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{output}: every byte in one event");
            assert_eq!(
                said.calls,
                [("write_file".to_string(), arguments.to_string())],
                "{output}"
            );
            let reasons = |events: &[Event]| {
                malformed(events)
                    .into_iter()
                    .map(|(_, why)| why)
                    .filter(|why| *why != MalformedReason::OpenAtASiblingsTag)
                    .collect::<Vec<_>>()
            };
            let as_closed = read(&[&closed]);
            assert_eq!(arguments_of(&as_closed, 0), arguments, "{closed}");
            assert_eq!(reasons(&events), reasons(&as_closed), "{output}");
            assert_eq!(endings(&events), endings(&as_closed), "{output}");
        }
        // The path's bytes streamed as they came; the content's tag added its close after them.
        let events = read(&[&call(&format!(
            "{sep}<path>a.txt{sep}<content>hi{sep}</content>"
        ))]);
        assert_eq!(
            fragments_of(&events, 0),
            [
                r#"{"path": ""#,
                "a.txt",
                "\"",
                r#", "content": ""#,
                "hi",
                "\"",
                "}"
            ]
        );
    }

    /// One function whose `days` is a list of objects, each with a string, an integer, a list
    /// of objects and an object.
    fn plan() -> Declared {
        declared(
            "plan",
            value!({"type": "object", "properties": {
                "days": {"type": "array", "items": {"type": "object", "properties": {
                    "day": {"type": "string"},
                    "minutes": {"type": "integer"},
                    "blocks": {"type": "array", "items": {"type": "object", "properties": {
                        "marks": {"type": "array", "items": {"type": "string"}}}}},
                    "notes": {"type": "object"},
                }}},
                "tags": {"type": "array", "items": {"type": "string"}},
            }}),
        )
    }

    /// One `plan` invoke with `body` as its elements, the template's separator before every tag.
    fn plan_call(body: &str) -> String {
        format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"plan\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated(body)
        )
    }

    /// The events of a call with `levels` nested `<d>` elements and an empty `<e>`, declared a
    /// list, in the innermost, which the first `</d>` cuts short.
    fn an_empty_list_under(levels: usize) -> Vec<Event<'static>> {
        let innermost = value!({"type": "object", "properties": {"e": {"type": "array"}}});
        let schema = (1..levels).fold(
            innermost,
            |schema, _| value!({"type": "object", "properties": {"d": schema}}),
        );
        let body = format!("{}<e>{}", "<d>".repeat(levels), "</d>".repeat(levels));
        let output = format!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"alert\">{}\
             ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            separated(&body)
        );
        run_with(
            declared(
                "alert",
                value!({"type": "object", "properties": {"d": schema}}),
            ),
            "",
            &[&output],
        )
    }

    /// A parameter the tool declares a list or an object, opened, left empty and never closed:
    /// the closing tag of the element directly around it follows. A closing tag is no value of
    /// a list or an object, so the element is written empty, as its own close would write it;
    /// one `Malformed { OpenAtTheParentsClose }` event of no bytes stands before its fragment,
    /// nothing is
    /// refused and the call closes whole: at every cut, for an object, with whitespace held in
    /// the element, and in the deepest element the reader takes an empty list in.
    #[test]
    fn a_declared_list_or_object_the_close_around_it_cut_short_is_written_empty() {
        use crate::{json::PartialJson, testing::the_same_at_every_cut};
        let read = |pieces: &[&str]| run_with(plan(), "", pieces);
        let output =
            plan_call("<days><item><day>Sun</day><minutes>0</minutes><blocks></item></days>");
        let said = the_same_at_every_cut(|pieces| read(pieces), &output);
        assert_eq!(
            said.calls,
            [(
                "plan".to_string(),
                r#"{"days": [{"day": "Sun", "minutes": 0, "blocks": []}]}"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&output]);
        assert_eq!(bytes(&events), output);
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(refused(&events), "");
        assert_eq!(ends(&events), 1);
        let counted = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the slip is counted");
        let after: Vec<&str> = events[counted..]
            .iter()
            .filter_map(|event| match event {
                Event::ToolCallArguments { json, .. } => Some(json.as_ref()),
                _ => None,
            })
            .collect();
        assert_eq!(after, [r#", "blocks": []"#, "}", "]", "}"]);

        for (body, written) in [
            (
                "<days><item><notes></item></days>",
                value!({"days": [{"notes": {}}]}),
            ),
            (
                "<days><item><blocks>\n </item></days>",
                value!({"days": [{"blocks": []}]}),
            ),
        ] {
            let output = plan_call(body);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{body}");
            assert_eq!(arguments(&events), written, "{body}");
            assert_eq!(
                reported(&events),
                [MalformedReason::OpenAtTheParentsClose],
                "{body}"
            );
            assert_eq!(refused(&events), "", "{body}");
        }

        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let events = an_empty_list_under(deepest - 2);
        assert_eq!(
            arguments(&events),
            value!({ "d": wrapped(value!({"e": []}), deepest - 3) })
        );
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(refused(&events), "");
    }

    /// The closing tag of an element around an open one, behind the template's separator,
    /// closes the open one with what it holds, then every element up to the one it names: a
    /// declared string with nothing in it is the empty string, a declared integer and an
    /// element the tool does not declare likewise, a declared list that holds text is written
    /// as its own close would write it, and a tag that names an element further out than the
    /// one directly around closes through all of them. One `Malformed { OpenAtTheParentsClose }`
    /// event of no bytes counts each slip; nothing is refused, and every call closes whole. The
    /// call's own closing tag closes an element left open the same way. One element deeper
    /// than the reader takes an empty list in, the element is refused as at its own close.
    #[test]
    fn the_close_around_an_open_element_closes_it_with_what_it_holds() {
        use crate::json::PartialJson;
        let read = |body: &str| run_with(plan(), "", &[&plan_call(body)]);

        for (body, written) in [
            (
                "<days><item><day></item></days>",
                value!({"days": [{"day": ""}]}),
            ),
            (
                "<days><item><day>Sun</item></days>",
                value!({"days": [{"day": "Sun"}]}),
            ),
            (
                "<days><item><minutes></item></days>",
                value!({"days": [{"minutes": ""}]}),
            ),
            (
                "<days><item><minutes>5</item></days>",
                value!({"days": [{"minutes": 5}]}),
            ),
            (
                "<days><item><extra></item></days>",
                value!({"days": [{"extra": ""}]}),
            ),
            (
                "<days><item><blocks>x</item></days>",
                value!({"days": [{"blocks": "x"}]}),
            ),
            (
                "<days><item><blocks><item><marks></blocks></item></days>",
                value!({"days": [{"blocks": [{"marks": []}]}]}),
            ),
            (
                "<days><item><day>Sun</days>",
                value!({"days": [{"day": "Sun"}]}),
            ),
            ("<tags>", value!({"tags": []})),
            ("<days><item><minutes>5", value!({"days": [{"minutes": 5}]})),
        ] {
            let events = read(body);
            assert_eq!(bytes(&events), plan_call(body), "{body}");
            assert_eq!(arguments(&events), written, "{body}");
            assert_eq!(
                reported(&events),
                [MalformedReason::OpenAtTheParentsClose],
                "{body}"
            );
            assert_eq!(refused(&events), "", "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
        }

        // The tag's bytes stand behind the first fragment it causes, a streamed string's
        // closing quote: no quote is written with nothing of the output behind it.
        let events = read("<days><item><day>Sun</item></days>");
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the slip is counted");
        assert!(
            matches!(
                &events[at..at + 3],
                [
                    Event::Malformed { text, why: MalformedReason::OpenAtTheParentsClose },
                    Event::ToolCallArguments { json: quote, source, .. },
                    Event::ToolCallArguments { json: brace, .. },
                ] if text.text.is_empty() && quote == "\"" && source.text == "</item>" && brace == "}"
            ),
            "{events:#?}"
        );

        let deepest = PartialJson::DEFAULT_MAX_DEPTH;
        let events = an_empty_list_under(deepest - 1);
        assert_eq!(
            arguments_of(&events, 0),
            format!("{{{}", "\"d\": {".repeat(deepest - 1))
        );
        assert_eq!(reported(&events), [MalformedReason::InvalidArguments]);
        assert_eq!(
            refused(&events),
            format!("<e>{}", "</d>".repeat(deepest - 1))
        );
    }

    /// Without the separator a closing tag inside an element that holds text, or nothing yet,
    /// is that element's text: the template writes the separator before every tag it writes
    /// and never inside a value. A string streams it, and the invoke's close closes the
    /// string; a value held for its close takes it, and with the start of a tag in its text
    /// only its own closing tag closes it, so the call's end refuses it. And a closing tag
    /// behind a separator stays the value's text when it pairs with an opening tag the value
    /// took as its text behind one: tags the model writes inside the value.
    #[test]
    fn without_the_separator_a_closing_tag_inside_an_element_is_its_text() {
        let unseparated = |body: &str| {
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"plan\">{body}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
            )
        };
        let events = run_with(
            plan(),
            "",
            &[&unseparated("<days><item><day></item></days>")],
        );
        assert_eq!(
            arguments(&events),
            value!({"days": [{"day": "</item></days>"}]})
        );
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheMarker]);

        let events = run_with(
            plan(),
            "",
            &[&unseparated("<days><item><minutes>5</item></days>")],
        );
        assert_eq!(arguments_of(&events, 0), r#"{"days": [{"#);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
        assert_eq!(refused(&events), "<minutes>5</item></days>");

        let nested = plan_call("<days><item><day><b>Sun</b> or <i>Mon</i></day></item></days>");
        let events = run_with(plan(), "", &[&nested]);
        assert_eq!(
            arguments(&events),
            value!({"days": [{"day": "<b>Sun</b> or <i>Mon</i>"}]})
        );
        assert!(reported(&events).is_empty(), "{events:#?}");
    }

    /// Two functions for the tests of what the table reads past a slip: `get_weather` with a
    /// string and an integer, and `typed` with an object, a list and scalars.
    fn weather_and_typed() -> Declared {
        use crate::testing::tool;
        Declared::of(&[
            tool(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"}, "days": {"type": "integer"}}}),
            ),
            tool(
                "typed",
                value!({"type": "object", "properties": {
                    "i": {"type": "integer"}, "n": {"type": "number"},
                    "b": {"type": "boolean"},
                    "o": {"type": "object", "properties": {
                        "k": {"type": "string"}, "q": {"type": "integer"}}},
                    "list": {"type": "array", "items": {"type": "string"}}}}),
            ),
        ])
    }

    /// One block with one invoke of `function` whose elements are `body`, the separator before
    /// every tag.
    fn block_of(function: &str, body: &str) -> String {
        separated(&format!(
            "<tool_call>\n<invoke name=\"{function}\">{body}</invoke>\n</tool_call>"
        ))
    }

    /// What the table said of `output`, the same at every cut of it: the events of the output
    /// in one piece, every byte accounted for.
    fn read_past_a_slip(output: &str) -> Vec<Event<'static>> {
        use crate::testing::the_same_at_every_cut;
        let read = |pieces: &[&str]| run_with(weather_and_typed(), "", pieces);
        the_same_at_every_cut(|pieces| read(pieces), output);
        let events = read(&[output]);
        assert_eq!(bytes(&events), output);
        events
    }

    /// The end of an invoke closes what the model left open in it, whichever end it is: the
    /// invoke's closing tag, the block's, or the next invoke's opening. A streamed string is
    /// closed where it stands (`OpenAtTheMarker`); a value held for its close is written with
    /// its text, an element with nothing in it as the empty value of its type, and the
    /// elements around them close with the members they have (`OpenAtTheParentsClose`). Nothing
    /// is refused, and every call closes whole.
    #[test]
    fn the_end_of_an_invoke_closes_what_the_model_left_open_in_it() {
        let open_string = MalformedReason::OpenAtTheMarker;
        let open_element = MalformedReason::OpenAtTheParentsClose;
        let invoke = "<invoke name=\"get_weather\">";
        let next = "<invoke name=\"get_weather\"><city>NYC</city></invoke>";
        for (output, written, slips) in [
            // The invoke's closing tag.
            (
                block_of("get_weather", "<city>Paris"),
                vec![value!({"city": "Paris"})],
                vec![open_string],
            ),
            (
                block_of("get_weather", "<days>3"),
                vec![value!({"days": 3})],
                vec![open_element],
            ),
            (
                block_of("get_weather", "<meta><text>7</text><flag>on"),
                vec![value!({"meta": {"text": 7, "flag": "on"}})],
                vec![open_element],
            ),
            (
                block_of("get_weather", "<meta><text>7</text><flag>"),
                vec![value!({"meta": {"text": 7, "flag": ""}})],
                vec![open_element],
            ),
            (
                block_of("get_weather", "<meta><text>7</text><flag></meta>"),
                vec![value!({"meta": {"text": 7, "flag": ""}})],
                vec![open_element],
            ),
            (
                block_of("typed", "<i>5</x><b>true</b><n>2.5"),
                vec![value!({"i": 5, "b": true, "n": 2.5})],
                vec![MalformedReason::MisnamedClosingTag, open_element],
            ),
            // The block's closing tag.
            (
                separated(&format!(
                    "<tool_call>\n{invoke}<city>Seattle</city></tool_call>"
                )),
                vec![value!({"city": "Seattle"})],
                vec![],
            ),
            (
                separated(&format!("<tool_call>\n{invoke}<city>Seattle</tool_call>")),
                vec![value!({"city": "Seattle"})],
                vec![open_string],
            ),
            (
                separated(&format!("<tool_call>\n{invoke}<days>5</tool_call>")),
                vec![value!({"days": 5})],
                vec![open_element],
            ),
            // The next invoke's opening.
            (
                separated(&format!(
                    "<tool_call>\n{invoke}<city>Seattle</city>\n{next}\n</tool_call>"
                )),
                vec![value!({"city": "Seattle"}), value!({"city": "NYC"})],
                vec![],
            ),
            (
                separated(&format!(
                    "<tool_call>\n{invoke}<city>Seattle{next}\n</tool_call>"
                )),
                vec![value!({"city": "Seattle"}), value!({"city": "NYC"})],
                vec![open_string],
            ),
            (
                separated(&format!("<tool_call>\n{invoke}<days>5{next}\n</tool_call>")),
                vec![value!({"days": 5}), value!({"city": "NYC"})],
                vec![open_element],
            ),
        ] {
            let events = read_past_a_slip(&output);
            let read: Vec<serde_json::Value> = (0..written.len() as u32)
                .map(|call| {
                    serde_json::from_str(&arguments_of(&events, call)).expect("whole arguments")
                })
                .collect();
            assert_eq!(read, written, "{output}");
            assert_eq!(reported(&events), slips, "{output}");
            assert_eq!(refused(&events), "", "{output}");
            assert!(
                endings(&events)
                    .iter()
                    .all(|(_, ended)| *ended == CallEnd::Closed),
                "{output}"
            );
        }
    }

    /// The end of the output closes nothing the model left open. An invoke the output ends
    /// inside, with an element open in it, the start of a tag, or no parameter yet, is a call
    /// the model did not end: its end says so (`stop` at the model's stop, `cut` at a cut),
    /// where the same bytes before the invoke's closing tag are a whole call. And what the
    /// syntax has no reading for still costs the call its close: text between elements, the
    /// start of a tag the separator cut short there, and a value held for its close with the
    /// start of a tag in its text, which only its own closing tag closes.
    #[test]
    fn the_end_of_the_output_closes_nothing_the_model_left_open() {
        let invoke = "<tool_call>\n<invoke name=\"get_weather\">";
        for body in [
            "",
            "<city>Seattle",
            "<city>Seattle</ci",
            "<days>5",
            "<meta><text>7</text>",
        ] {
            let open = separated(&format!("{invoke}{body}"));
            for (finish, ended) in [
                (EngineFinish::Stop, CallEnd::Stop),
                (EngineFinish::Length, CallEnd::Cut),
            ] {
                let events = drive_to(
                    &mut Engine::new(minimax_m3(), weather_and_typed()),
                    "",
                    &[&open],
                    finish,
                );
                assert_eq!(bytes(&events), open, "{body}");
                assert_eq!(endings(&events), [(0, ended)], "{body}");
            }
        }
        for (body, lost) in [
            (
                "<city>Seattle</city> and <days>5</days>",
                MalformedReason::TextBetweenTags,
            ),
            ("<city>Seattle</city><da", MalformedReason::TextBetweenTags),
            ("<days>5</da", MalformedReason::TagCutShort),
            ("<days>5<b</day>", MalformedReason::TagCutShort),
        ] {
            let events = run_with(weather_and_typed(), "", &[&block_of("get_weather", body)]);
            assert_eq!(reported(&events), [lost], "{body}");
            assert!(
                serde_json::from_str::<serde_json::Value>(&arguments_of(&events, 0)).is_err(),
                "{body}: no close for the call"
            );
        }
    }

    /// A pair of tags the model writes inside a declared string, the separator before the
    /// opening tag alone: the closing tag pairs with it all the same, so the separator-led
    /// close of the element around the string closes through, and the next parameter stands.
    /// Tags inside such a pair count too, separator or not, so markup nested in the value
    /// pairs tag for tag and the separator-led close of the pair stays the value's text.
    #[test]
    fn a_tag_inside_a_string_pairs_with_its_close_with_or_without_the_separator() {
        let sep = SEPARATOR;
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<k>{sep}<b>x</b>\
             {sep}</o>{sep}<i>5{sep}</i>{sep}</invoke>\n{sep}</tool_call>"
        );
        let events = read_past_a_slip(&output);
        assert_eq!(arguments(&events), value!({"o": {"k": "<b>x</b>"}, "i": 5}));
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);

        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<k>{sep}<o><b>x</b>\
             {sep}</o>{sep}</k>{sep}<q>1{sep}</q>{sep}</o>{sep}</invoke>\n{sep}</tool_call>"
        );
        let events = read_past_a_slip(&output);
        assert_eq!(
            arguments(&events),
            value!({"o": {"k": "<o><b>x</b></o>", "q": 1}})
        );
        assert!(reported(&events).is_empty(), "{:?}", reported(&events));
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);

        // The count is no match of names: an opening tag inside the markup that never closes
        // (a generic's `<String>`) holds it up, so the separator-led close of the element
        // around the string after it is the string's text, as every such close was before
        // closes behind a separator were read; the invoke's close then ends the string.
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<k>{sep}<pre>\
             Vec<String>{sep}</pre>{sep}</o>{sep}<i>5{sep}</i>{sep}</invoke>\n{sep}</tool_call>"
        );
        let events = read_past_a_slip(&output);
        assert_eq!(
            arguments(&events),
            value!({"o": {"k": "<pre>Vec<String></pre></o><i>5</i>"}})
        );
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheMarker]);
    }

    /// Whether a held value's text has the start of a tag in it is asked of each byte once: a
    /// long value with a `<` in it, then as many separator-led closing tags of the element
    /// around it (each the value's text, since the `<` leaves what the model meant unknown),
    /// reads in work in proportion to its length, where asking the text before each tag would
    /// cost the square of it. The call's end refuses the value, as any with a tag cut short.
    #[test]
    fn a_held_values_text_is_looked_at_for_a_tag_once() {
        let n = 2_000;
        let sep = SEPARATOR;
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"typed\">{sep}<o>{sep}<q>{}<b{}\
             {sep}</invoke>\n{sep}</tool_call>",
            "1".repeat(n),
            format!("{sep}</o>").repeat(n)
        );
        xml::HELD_ASKED.with(|asked| asked.set(0));
        let events = run_with(weather_and_typed(), "", &[&output]);
        let asked = xml::HELD_ASKED.with(|asked| asked.get());
        assert!(
            asked <= 2 * output.len(),
            "{asked} bytes asked of a {}-byte output",
            output.len()
        );
        assert_eq!(bytes(&events), output);
        assert_eq!(reported(&events), [MalformedReason::TagCutShort]);
    }

    /// A closing tag behind the separator that names nothing open, inside an element that
    /// holds text: the table reads it as the element's own close under another name, and the
    /// value is the text before it, typed as the tool declares it
    /// (`Malformed { MisnamedClosingTag }`, of no bytes). The element's own close after it,
    /// and any closing tag that names nothing open between elements, is ignored
    /// (`Malformed { StrayClosingTag }`, its bytes refused). Nothing else is refused, and the
    /// call closes whole.
    #[test]
    fn a_closing_tag_that_names_nothing_open_closes_a_value_and_is_ignored_between_elements() {
        let misnamed = MalformedReason::MisnamedClosingTag;
        let stray = MalformedReason::StrayClosingTag;
        for (function, body, written, slips, ignored) in [
            (
                "get_weather",
                "<city>Paris</town>",
                value!({"city": "Paris"}),
                vec![misnamed],
                "",
            ),
            (
                "get_weather",
                "<city>Paris</town></city>",
                value!({"city": "Paris"}),
                vec![misnamed, stray],
                "</city>",
            ),
            (
                "get_weather",
                "<city>Paris</city></town>",
                value!({"city": "Paris"}),
                vec![stray],
                "</town>",
            ),
            (
                "get_weather",
                "<days>3</day>",
                value!({"days": 3}),
                vec![misnamed],
                "",
            ),
            (
                "get_weather",
                "<days>3</day></days>",
                value!({"days": 3}),
                vec![misnamed, stray],
                "</days>",
            ),
            (
                "get_weather",
                "<days>3</days></day>",
                value!({"days": 3}),
                vec![stray],
                "</day>",
            ),
            (
                "typed",
                "<o><k>v</key><q>7</q></o>",
                value!({"o": {"k": "v", "q": 7}}),
                vec![misnamed],
                "",
            ),
            (
                "typed",
                "<o><k>v</k></k></o>",
                value!({"o": {"k": "v"}}),
                vec![stray],
                "</k>",
            ),
            (
                "typed",
                "<list><item>x</item></item><item>y</item></list>",
                value!({"list": ["x", "y"]}),
                vec![stray],
                "</item>",
            ),
            (
                "get_weather",
                "<city>Paris</city></call>\n",
                value!({"city": "Paris"}),
                vec![stray],
                "</call>",
            ),
        ] {
            let events = read_past_a_slip(&block_of(function, body));
            assert_eq!(arguments(&events), written, "{body}");
            assert_eq!(reported(&events), slips, "{body}");
            assert_eq!(refused(&events), ignored, "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
        }
        // The value's close, misnamed, closes a streamed string where it stands: the closing
        // quote goes out with the tag as its source, behind the one event.
        let events = read_past_a_slip(&block_of("get_weather", "<city>Paris</town>"));
        let at = events
            .iter()
            .position(|event| matches!(event, Event::Malformed { .. }))
            .expect("the slip is counted");
        assert!(
            matches!(
                &events[at..at + 2],
                [
                    Event::Malformed { text, why: MalformedReason::MisnamedClosingTag },
                    Event::ToolCallArguments { json, source, .. }
                ] if text.text.is_empty() && json == "\"" && source.text == "</town>"
            ),
            "{events:#?}"
        );
    }

    /// The reading has a cost, written down here. The table takes a closing tag behind the
    /// separator for structure, because the template writes the separator before every tag it
    /// writes and never inside a value. A model that writes the separator before a closing tag
    /// inside a value, as the value's own text, has the value end there. Where text follows,
    /// it is text between elements: refused, and the call gets no close, so its arguments are
    /// no whole value. Where only closing tags follow, they are ignored and the call
    /// closes whole with the shorter value, under `MisnamedClosingTag` alone: the one shape
    /// this reading delivers changed. Without the separator the same tags are the value's
    /// text, and so is a pair of tags the value opened and closed behind separators. A tag a
    /// string took as its text without the separator does not keep a separator-led close from
    /// this reading, as the start of a tag in a held value does: a string's text streamed as it
    /// came, and a `<` in it is as often the value's own (code, markup) as a tag left open.
    #[test]
    fn a_closing_tag_behind_the_separator_inside_a_value_ends_the_value_there() {
        let edit = || {
            declared(
                "edit",
                value!({"type": "object", "properties": {
                    "content": {"type": "string"}, "old_string": {"type": "string"}}}),
            )
        };
        let call = |body: &str| {
            format!(
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"edit\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                body.replace('^', SEPARATOR)
            )
        };
        let read = |body: &str| run_with(edit(), "", &[&call(body)]);

        // Text after the tag: the value ends at the tag, the text is refused, no close.
        let events = read("^<content>line one^</p>line two^</content>");
        assert_eq!(
            bytes(&events),
            call("^<content>line one^</p>line two^</content>")
        );
        assert_eq!(arguments_of(&events, 0), r#"{"content": "line one""#);
        assert_eq!(
            reported(&events),
            [
                MalformedReason::MisnamedClosingTag,
                MalformedReason::TextBetweenTags,
                MalformedReason::TextBetweenTags,
                MalformedReason::StrayClosingTag,
            ]
        );
        assert_eq!(refused(&events), "line two</content>");

        // Only closing tags after it: the call closes whole, with the value cut to nothing.
        let events = read("^<old_string>^</ul>\n^</nav>^</old_string>");
        assert_eq!(arguments(&events), value!({"old_string": ""}));
        assert_eq!(
            reported(&events),
            [
                MalformedReason::MisnamedClosingTag,
                MalformedReason::StrayClosingTag,
                MalformedReason::StrayClosingTag,
            ]
        );
        assert_eq!(refused(&events), "</nav></old_string>");
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);

        // A string's own `<b>`, without the separator, leaves the separator-led `</b>` the
        // misnamed close of the string all the same.
        let events = read("^<content>a <b>x^</b> y^</content>");
        assert_eq!(arguments_of(&events, 0), r#"{"content": "a <b>x""#);
        assert_eq!(
            reported(&events),
            [
                MalformedReason::MisnamedClosingTag,
                MalformedReason::TextBetweenTags,
                MalformedReason::StrayClosingTag,
            ]
        );

        // The same bytes without the separator before the inner tags are the value, whole.
        let events = read("^<old_string></ul>\n</nav>^</old_string>");
        assert_eq!(arguments(&events), value!({"old_string": "</ul>\n</nav>"}));
        assert!(reported(&events).is_empty(), "{events:#?}");
        let events = read("^<content>line one</p>line two^</content>");
        assert_eq!(
            arguments(&events),
            value!({"content": "line one</p>line two"})
        );
        // And a pair the value opened and closed behind separators is its text too.
        let events = read("^<content>^<p>line one^</p>line two^</content>");
        assert_eq!(
            arguments(&events),
            value!({"content": "<p>line one</p>line two"})
        );
        assert!(reported(&events).is_empty(), "{events:#?}");
    }

    /// A closing tag that names an open element further out, an inner close left out (`</range>`
    /// missing), closes the elements inside it first and then the one it names: the tag says
    /// where the model is, so the members after it land where the model wrote them (`limit` at
    /// the top, not inside `range`), and the call closes whole behind one
    /// `Malformed { OpenAtTheParentsClose }` event of no bytes. A closing tag that names
    /// nothing open costs the call nothing, inside a container as at the top.
    #[test]
    fn a_close_that_skips_an_inner_one_closes_through_it_and_one_that_names_nothing_open_is_free() {
        use crate::testing::the_same_at_every_cut;
        let search = || {
            declared(
                "search",
                value!({"type": "object", "properties": {
                    "filter": {"type": "object", "properties": {
                        "range": {"type": "object", "properties": {"gte": {"type": "integer"}}},
                    }},
                    "limit": {"type": "integer"},
                }}),
            )
        };
        let invoke = |body: &str| {
            format!(
                "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"search\">{}\
                 ]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                separated(body)
            )
        };
        let read = |pieces: &[&str]| run_with(search(), "", pieces);
        let misnested = invoke("<filter><range><gte>5</gte></filter><limit>10</limit>");
        let said = the_same_at_every_cut(|pieces| read(pieces), &misnested);
        assert_eq!(
            said.calls,
            [(
                "search".to_string(),
                r#"{"filter": {"range": {"gte": 5}}, "limit": 10}"#.to_string()
            )]
        );
        assert_eq!(said.content, "");
        let events = read(&[&misnested]);
        assert_eq!(bytes(&events), misnested);
        assert_eq!(reported(&events), [MalformedReason::OpenAtTheParentsClose]);
        assert_eq!(refused(&events), "");
        assert_eq!(ends(&events), 1);

        let stray = invoke("<filter><range><gte>5</gte></range></bogus></filter><limit>10</limit>");
        let said = the_same_at_every_cut(|pieces| read(pieces), &stray);
        assert_eq!(
            said.calls,
            [(
                "search".to_string(),
                r#"{"filter": {"range": {"gte": 5}}, "limit": 10}"#.to_string()
            )]
        );
        let events = read(&[&stray]);
        assert_eq!(bytes(&events), stray);
        assert_eq!(
            arguments(&events),
            value!({"filter": {"range": {"gte": 5}}, "limit": 10})
        );
        assert_eq!(reported(&events), [MalformedReason::StrayClosingTag]);
        assert_eq!(refused(&events), "</bogus>");
        assert_eq!(ends(&events), 1);
    }

    /// A closing tag between a block's invokes names nothing open, since no invoke is: it is
    /// ignored, counted by one `Malformed { StrayClosingTag }` event of no bytes, its bytes
    /// dropped as a malformed call's and never content. The call before it is whole, and one
    /// after it is read. Other text between invokes is still text where a call should be.
    #[test]
    fn a_closing_tag_between_a_blocks_invokes_is_ignored() {
        use crate::testing::the_same_at_every_cut;
        let call = "<invoke name=\"get_weather\"><city>Seattle</city></invoke>";
        let next = "<invoke name=\"get_weather\"><city>NYC</city></invoke>";
        let read = |pieces: &[&str]| run_with(get_weather(), "", pieces);
        for (output, calls, ignored) in [
            (format!("<tool_call>\n{call}\n</invoke>"), 1, "</invoke>"),
            (
                format!("<tool_call>\n{call}\n</invoke></tool_call>"),
                1,
                "</invoke>",
            ),
            (
                format!("<tool_call>\n{call}</city>\n</tool_call>"),
                1,
                "</city>",
            ),
            (
                format!("<tool_call>\n{call}\n</invoke>\n{next}\n</tool_call>"),
                2,
                "</invoke>",
            ),
        ] {
            let output = separated(&output);
            the_same_at_every_cut(|pieces| read(pieces), &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output);
            assert_eq!(names(&events).len(), calls, "{output}");
            assert_eq!(arguments(&events), value!({"city": "Seattle"}), "{output}");
            assert_eq!(
                malformed(&events),
                [(String::new(), MalformedReason::StrayClosingTag)],
                "{output}"
            );
            assert_eq!(refused(&events), ignored, "{output}");
            assert_eq!(content(&events), "", "{output}");
            assert!(
                endings(&events)
                    .iter()
                    .all(|(_, ended)| *ended == CallEnd::Closed),
                "{output}"
            );
        }
        let prose = separated(&format!("<tool_call>\n{call}\nand then\n</tool_call>"));
        let events = read(&[&prose]);
        let reasons: Vec<MalformedReason> =
            malformed(&events).into_iter().map(|(_, why)| why).collect();
        assert!(
            !reasons.is_empty()
                && reasons
                    .iter()
                    .all(|why| *why == MalformedReason::TextBetweenCalls),
            "{reasons:?}"
        );
    }

    /// A closing tag in prose between a block's invokes is the prose's: once the model has
    /// written text there, a closing tag after it stands where the model wrote it, in the
    /// content the client reads, whole and at every cut. Only a closing tag with no text before
    /// it since the last invoke is ignored. The prose is still text where a call should be.
    #[test]
    fn a_closing_tag_in_prose_between_a_blocks_invokes_stays_in_the_prose() {
        let call = "<invoke name=\"get_weather\"><city>Seattle</city></invoke>";
        let next = "<invoke name=\"get_weather\"><city>NYC</city></invoke>";
        for (output, prose, calls) in [
            (
                format!("<tool_call>\n{call}\nNow <code>g</code> next\n{next}\n</tool_call>"),
                "Now <code>g</code> next",
                2,
            ),
            (
                "<tool_call>\nI would call </tool> here\n</tool_call>".to_string(),
                "I would call </tool> here",
                0,
            ),
            (
                format!("<tool_call>\n{call}\nsee</invoke>\n</tool_call>"),
                "see</invoke>",
                1,
            ),
            (
                format!("<tool_call>\n{call}\nsee ]<]minimax[>[</city> there\n</tool_call>"),
                "see </city> there",
                1,
            ),
        ] {
            let read = |pieces: &[&str]| run_with(get_weather(), "", pieces);
            let whole = read(&[&output]);
            assert_eq!(bytes(&whole), output);
            assert_eq!(names(&whole).len(), calls, "{output}");
            assert_eq!(shown(&whole).as_deref(), Some(prose), "{output}");
            assert_eq!(streamed(&whole), prose, "{output}");
            assert!(reported(&whole).is_empty(), "{output}: {whole:#?}");
            assert_eq!(refused(&whole), "", "{output}");
            let reasons: Vec<MalformedReason> =
                malformed(&whole).into_iter().map(|(_, why)| why).collect();
            assert!(
                !reasons.is_empty()
                    && reasons
                        .iter()
                        .all(|why| *why == MalformedReason::TextBetweenCalls),
                "{output}: {reasons:?}"
            );
            for cut in (1..output.len()).filter(|&cut| output.is_char_boundary(cut)) {
                let events = read(&[&output[..cut], &output[cut..]]);
                assert_eq!(bytes(&events), output, "cut at {cut}");
                assert_eq!(shown(&events).as_deref(), Some(prose), "cut at {cut}");
                assert_eq!(streamed(&events), prose, "cut at {cut}");
            }
            let pieces: Vec<&str> = output
                .char_indices()
                .map(|(at, c)| &output[at..at + c.len_utf8()])
                .collect();
            let events = read(&pieces);
            assert_eq!(shown(&events).as_deref(), Some(prose), "{output}");
        }
    }

    /// Whether a closing tag between a block's invokes stands in prose is asked of each byte of a
    /// piece once, however many tags follow: a piece of spaces, a word and as many closing tags,
    /// fed whole, costs work in proportion to its length, where asking the run before each tag
    /// would cost the square of it. The tags are the prose's, as the model wrote them.
    #[test]
    fn prose_before_the_tags_between_invokes_is_asked_of_each_byte_once() {
        let n = 2_000;
        let piece = format!("{}x{}", " ".repeat(n), "</a>".repeat(n));
        let output = format!("</mm:think><tool_call>\n{piece}\n</tool_call>");
        crate::engine::PROSE_ASKED.with(|asked| asked.set(0));
        let events = run_with(get_weather(), "", &[&output]);
        let asked = crate::engine::PROSE_ASKED.with(|asked| asked.get());
        assert!(
            asked <= piece.len(),
            "{asked} bytes asked of a {}-byte piece",
            piece.len()
        );
        assert_eq!(bytes(&events), output);
        assert!(reported(&events).is_empty(), "{:?}", reported(&events));
        assert_eq!(shown(&events).as_deref(), Some(piece.trim_start()));
    }

    /// A closing tag between a block's invokes is held while it is read, up to 128 bytes: a
    /// longer run that has not closed is no tag's name, and is the stay's text from there,
    /// released as it arrives. Fed a byte at a time, the bytes no event has accounted for stay
    /// within that bound, and the output reads the same as in one piece.
    #[test]
    fn a_tag_read_between_a_blocks_invokes_is_held_within_a_bound() {
        let call = "<invoke name=\"get_weather\"><city>Seattle</city></invoke>";
        for tail in [
            format!("</{}", "x".repeat(20_000)),
            format!("</{}>\n</tool_call>", "x".repeat(300)),
            format!("</{}>\n</tool_call>", "x".repeat(120)),
        ] {
            let output = format!("<tool_call>\n{call}\n{tail}");
            let mut engine = Engine::new(minimax_m3(), get_weather());
            let mut events = Vec::new();
            let mut accounted = 0;
            let mut most = 0;
            for (fed, c) in output.char_indices() {
                let mut out = crate::Events::new();
                crate::Parser::feed(
                    &mut engine,
                    crate::Input::Delta {
                        token_ids: &[],
                        text: &output[fed..fed + c.len_utf8()],
                        spans: &[],
                    },
                    &mut out,
                )
                .expect("a delta");
                accounted += out.text().len();
                most = most.max(fed + c.len_utf8() - accounted);
                events.extend(out.into_owned().drain());
            }
            let mut out = crate::Events::new();
            crate::Parser::feed(
                &mut engine,
                crate::Input::End {
                    finish: EngineFinish::Stop,
                },
                &mut out,
            )
            .expect("the end");
            events.extend(out.into_owned().drain());
            assert!(most <= 128 + SEPARATOR.len(), "{most} bytes held");
            assert_eq!(bytes(&events), output);
            let whole = run_with(get_weather(), "", &[&output]);
            assert_eq!(crate::testing::said(&events), crate::testing::said(&whole));
            // A tag within the bound is read as one, and ignored; a longer one is text.
            let ignored = reported(&whole) == [MalformedReason::StrayClosingTag];
            assert_eq!(ignored, tail.len() < 200 && tail.ends_with("</tool_call>"));
        }
    }

    /// The draw a fleet verifier once saw on the attributed syntax, on this one: an invoke that
    /// names the tool and writes its arguments as text where the syntax has elements, so it read
    /// no member. The call used to close as `{}`, a well-formed call under `tool_calls` with
    /// nothing on the wire saying it had failed. Now it is no whole call: the syntax writes no
    /// close for it, so its arguments are no JSON value, which a chat client's own reader
    /// refuses and the Responses item says (`incomplete`); the refused bytes are counted and
    /// never content; the Messages block keeps the `{}` a cut call's has, as the adapter's notes
    /// say.
    #[test]
    fn a_call_whose_every_argument_the_syntax_refused_is_no_whole_call_to_any_client() {
        use crate::{adapt, testing::the_same_at_every_cut};
        const OUTPUT: &str = concat!(
            "</mm:think>]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"add_integers\">",
            "a: 17, b: 25]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>"
        );
        let read = |pieces: &[&str]| run_with(tools(), "", pieces);
        let said = the_same_at_every_cut(|pieces| read(pieces), OUTPUT);
        assert_eq!(said.content, "");
        assert_eq!(said.reasoning, "");
        assert_eq!(said.calls, [("add_integers".to_string(), String::new())]);

        let events = read(&[OUTPUT]);
        assert_eq!(bytes(&events), OUTPUT);
        assert!(events.iter().any(|event| matches!(
            event,
            Event::Malformed { text, why: MalformedReason::TextBetweenTags } if text.text.is_empty()
        )));
        let refused = refused(&events);
        assert!(
            refused.contains("17") && refused.contains("25"),
            "{refused:?}"
        );

        // Chat Completions: the call, under `tool_calls`, with arguments a strict reader refuses.
        let choice = chat::message(0, &events);
        assert_eq!(choice.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(choice.message.content, None);
        let calls = choice.message.tool_calls.as_deref().expect("a call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "add_integers");
        let arguments = calls[0].function.arguments.as_deref().expect("arguments");
        assert!(
            serde_json::from_str::<serde_json::Value>(arguments).is_err(),
            "{arguments:?} reads as a whole value"
        );

        // Responses: the item says the call is incomplete.
        let output = adapt::responses::output("resp", &events);
        let items = serde_json::to_value(&output.items).expect("wire");
        assert_eq!(items.as_array().map(Vec::len), Some(1), "{items}");
        assert_eq!(items[0]["type"], "function_call", "{items}");
        assert_eq!(items[0]["name"], "add_integers", "{items}");
        assert_eq!(items[0]["status"], "incomplete", "{items}");

        // Messages: the block carries `{}`, as a cut call's does; the call is not refused.
        let message = adapt::messages::output(&events);
        assert!(message.refused.is_empty(), "{:?}", message.refused);
        let blocks = serde_json::to_value(&message.content).expect("wire");
        assert_eq!(blocks[0]["type"], "tool_use", "{blocks}");
        assert_eq!(blocks[0]["input"], serde_json::json!({}), "{blocks}");
    }

    /// A parameter the model writes again keeps its first value: the first was streamed when
    /// the second's tag came, so the second is never written, and the arguments stay a JSON
    /// object with one value per key. One `Malformed { KeyWrittenTwice }` event of no bytes says
    /// so at that tag, the second value's bytes leave dropped, and the call is whole. A member
    /// after it is written, a third value is dropped as the second, and an object nested in the
    /// arguments keeps its first value the same way; a list's items are no keys and all stay.
    /// Read whole, one character at a time and at every two-way cut, each output says the same.
    #[test]
    fn a_parameter_written_again_keeps_its_first_value() {
        let sep = SEPARATOR;
        let declared = || {
            declared(
                "get_weather",
                value!({"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "o": {"type": "object", "properties": {"k": {"type": "string"}}},
                    "list": {"type": "array", "items": {"type": "string"}},
                }}),
            )
        };
        let read = |pieces: &[&str]| run_with(declared(), "", pieces);
        let call = |body: &str| {
            format!(
                "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"get_weather\">{}{sep}</invoke>\n\
                 {sep}</tool_call>",
                body.replace('<', &format!("{sep}<"))
            )
        };
        for (body, expected, repeats) in [
            (
                "<city>Seattle</city><city>NYC</city>",
                value!({"city": "Seattle"}),
                1,
            ),
            (
                "<city>A</city><city>B</city><days>3</days><city>C</city>",
                value!({"city": "A", "days": 3}),
                2,
            ),
            ("<o><k>a</k><k>b</k></o>", value!({"o": {"k": "a"}}), 1),
            (
                "<o><k>a</k></o><o><k>b</k></o>",
                value!({"o": {"k": "a"}}),
                1,
            ),
            (
                "<list><item>x</item><item>y</item></list>",
                value!({"list": ["x", "y"]}),
                0,
            ),
            // An object's keys are its own: a nested object may hold its parent's key.
            (
                "<city>A</city><o><city>B</city><k>x</k><city>C</city></o><k>y</k>",
                value!({"city": "A", "o": {"city": "B", "k": "x"}, "k": "y"}),
                1,
            ),
            // Left open at the invoke's close, the second value is dropped all the same.
            ("<city>A</city><city>B", value!({"city": "A"}), 1),
        ] {
            let output = call(body);
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{body}: every byte in one event");
            assert_eq!(
                said.calls,
                [("get_weather".to_string(), arguments_of(&events, 0))],
                "{body}"
            );
            assert_eq!(arguments(&events), expected, "{body}");
            assert_eq!(endings(&events), [(0, CallEnd::Closed)], "{body}");
            assert_eq!(
                malformed(&events),
                vec![(String::new(), MalformedReason::KeyWrittenTwice); repeats],
                "{body}: only the repeat is counted"
            );
            let characters: Vec<&str> = output
                .char_indices()
                .map(|(at, character)| &output[at..at + character.len_utf8()])
                .collect();
            assert_eq!(
                malformed(&read(&characters)),
                malformed(&events),
                "{body}: one character at a time"
            );
        }
        // The first value streamed as it came: the second's tag adds nothing after it.
        let events = read(&[&call("<city>Seattle</city><city>NYC</city>")]);
        assert_eq!(
            fragments_of(&events, 0),
            [r#"{"city": ""#, "Seattle", "\"", "}"]
        );
    }

    /// An object of more members than a list is walked for keeps finding a key written again:
    /// past 64 keys its keys are in a set, an object nested in it keeps its own, and the set
    /// stands after the nested object closes.
    #[test]
    fn a_key_written_again_is_found_in_an_object_of_many_members() {
        let sep = SEPARATOR;
        let mut body: String = (0..70).map(|at| format!("<k{at}>{at}</k{at}>")).collect();
        body.push_str("<k0>again</k0><o><a>1</a><a>2</a><b>3</b></o><k69>again</k69><z>last</z>");
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"f\">{}{sep}</invoke>\n{sep}</tool_call>",
            body.replace('<', &format!("{sep}<"))
        );
        let events = run_with(Declared::default(), "", &[&output]);
        assert_eq!(bytes(&events), output);
        let mut expected: serde_json::Map<String, serde_json::Value> =
            (0..70).map(|at| (format!("k{at}"), value!(at))).collect();
        expected.insert("o".to_string(), value!({"a": 1, "b": 3}));
        expected.insert("z".to_string(), value!("last"));
        assert_eq!(arguments(&events), serde_json::Value::Object(expected));
        assert_eq!(
            malformed(&events),
            vec![(String::new(), MalformedReason::KeyWrittenTwice); 3]
        );
        let written = arguments_of(&events, 0);
        assert_eq!(written.matches("\"k0\"").count(), 1, "{written}");
        assert_eq!(written.matches("\"a\"").count(), 1, "{written}");
        // An object nested after five keys, past the four kept in place, moves its own run to a
        // set at its 65th key and leaves the parent's run as it was; so does one nested after two
        // keys, its run starting under the four.
        for lead in [2, 5] {
            let mut body: String = (0..lead).map(|at| format!("<t{at}>{at}</t{at}>")).collect();
            body.push_str("<o>");
            body.extend((0..66).map(|at| format!("<k{at}>{at}</k{at}>")));
            body.push_str("<k3>again</k3><t0>inner</t0><t0>again</t0></o><t1>again</t1><z>1</z>");
            let output = format!(
                "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"f\">{}{sep}</invoke>\n\
                 {sep}</tool_call>",
                body.replace('<', &format!("{sep}<"))
            );
            let events = run_with(Declared::default(), "", &[&output]);
            assert_eq!(bytes(&events), output);
            let mut inner: serde_json::Map<String, serde_json::Value> =
                (0..66).map(|at| (format!("k{at}"), value!(at))).collect();
            inner.insert("t0".to_string(), value!("inner"));
            let mut expected: serde_json::Map<String, serde_json::Value> =
                (0..lead).map(|at| (format!("t{at}"), value!(at))).collect();
            expected.insert("o".to_string(), serde_json::Value::Object(inner));
            expected.insert("z".to_string(), value!(1));
            assert_eq!(
                arguments(&events),
                serde_json::Value::Object(expected),
                "{lead}"
            );
            assert_eq!(
                malformed(&events),
                vec![(String::new(), MalformedReason::KeyWrittenTwice); 3],
                "{lead}"
            );
        }
    }

    /// Where the reading of a key written again meets the call's end or a close out of its place.
    /// Each reads as the same bytes do without the repeat: the stop refuses a value held for its
    /// close that it finds open, the invoke's close drops one with plain text and refuses one
    /// whose text has a tag in it, and the cut cuts; a nesting past the bound inside it refuses
    /// the rest of the call. A close that names the second value or an element around it, with
    /// an inner close left out, closes through to that element, so the skip ends there and the
    /// members after it are written.
    #[test]
    fn the_end_or_a_close_left_out_inside_a_key_written_again() {
        let sep = SEPARATOR;
        let separated = |body: &str| body.replace('<', &format!("{sep}<"));
        let head = format!("</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"f\">");
        let closed =
            |body: &str| format!("{head}{}{sep}</invoke>\n{sep}</tool_call>", separated(body));
        let deep = format!("<o>1</o><o>{}1", "<d>".repeat(34));
        for (output, finish, ended, written, reasons) in [
            (
                format!("{head}{}", separated("<city>A</city><city>B")),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"city": "A""#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            // At the invoke's close the repeated value with plain text drops; with the tags after
            // it read as its text, it is refused, as without the repeat.
            (
                closed("<days>3</days><days>4"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            (
                closed("<days>3</days><days>4<units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"days": 3"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            (
                format!("{head}{}", separated("<city>A</city><city>B")),
                EngineFinish::Length,
                CallEnd::Cut,
                r#"{"city": "A""#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("<city>B", MalformedReason::UnterminatedRegion),
                ],
            ),
            (
                closed(&deep),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": 1"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::InvalidArguments),
                ],
            ),
            // `</o>` closes the second `<k>`, `<x>` closed, and `<o>` around it: `days` stands.
            (
                closed("<o><k>a</k><k><x>1</x></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"k": "a"}, "days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</o>` names the second `<o>` itself, with `<p>` left open in it.
            (
                closed("<o><p><q>1</q></p></o><o><p><q>2</q></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"p": {"q": 1}}, "days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</loc>` behind the separator inside the second value's `<lat>` closes through it,
            // so the skip ends and `units` stands.
            (
                closed("<loc><lat>1</lat></loc><loc><lat>2</loc><units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"loc": {"lat": 1}, "units": "metric"}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // Without the separator the tags are the leaf's text, and the end finds the leaf
            // open: refused, as without the repeat, so `units` is not silently lost.
            (
                format!(
                    "{head}{}2</loc><units>metric</units>{sep}</invoke>\n{sep}</tool_call>",
                    separated("<loc><lat>1</lat></loc><loc><lat>")
                ),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"loc": {"lat": 1}"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            // A tag the stop cut short between elements inside the second value: refused, as
            // without the repeat.
            (
                format!("{head}{}", separated("<o>1</o><o><x>2</x><uni")),
                EngineFinish::Stop,
                CallEnd::Stop,
                r#"{"o": 1"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::TagCutShort),
                ],
            ),
            // A misnamed close behind the separator ends the repeated value, and a close naming
            // the object around a repeat nested in it closes through: `units` stands.
            (
                closed("<city>A</city><city>B</city2><units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"city": "A", "units": "metric"}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            (
                closed("<loc><lat>1</lat><lat>2</loc><units>metric</units>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"loc": {"lat": 1}, "units": "metric"}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</a>` closes `<b>` through inside the second value, and `<days>` stands inside it,
            // as without the repeat: dropped with it, at no cost.
            (
                closed("<o>1</o><o><a><b><c>1</c></a><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": 1}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // A close out of place under the second value (`</a>` with `<b>` open) closes
            // through, and the closes after it name nothing open: all its own, at no cost.
            (
                closed("<o><a>1</a></o><o><a><b><c>1</c></a></b></a></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"a": 1}, "days": 3}"#,
                vec![("", MalformedReason::KeyWrittenTwice)],
            ),
            // `</o>` closes through the second `<a>` and `<p>` around it: `<p>` stands outside
            // the repeat, and its close left out is counted as without it, after a value or a
            // child.
            (
                closed("<o><p><a>1</a><a>2</o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"p": {"a": 1}}, "days": 3}"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::OpenAtTheParentsClose),
                ],
            ),
            (
                closed("<o><p><a>1</a><a><x>2</x></o><days>3</days>"),
                EngineFinish::Stop,
                CallEnd::Closed,
                r#"{"o": {"p": {"a": 1}}, "days": 3}"#,
                vec![
                    ("", MalformedReason::KeyWrittenTwice),
                    ("", MalformedReason::OpenAtTheParentsClose),
                ],
            ),
        ] {
            let read = |pieces: &[&str]| {
                drive_to(
                    &mut Engine::new(minimax_m3(), Declared::default()),
                    "",
                    pieces,
                    finish.clone(),
                )
            };
            let said = crate::testing::the_same_at_every_cut(read, &output);
            let events = read(&[&output]);
            assert_eq!(bytes(&events), output, "{output}: every byte in one event");
            assert_eq!(
                said.calls,
                [("f".to_string(), written.to_string())],
                "{output}"
            );
            assert_eq!(endings(&events), [(0, ended)], "{output}");
            let reasons: Vec<_> = reasons
                .into_iter()
                .map(|(text, why)| (text.to_string(), why))
                .collect();
            assert_eq!(malformed(&events), reasons, "{output}");
        }
        // A streamed string the stop finds open in the second value drops quietly, and the stop
        // still says once that it ended the call, as it closes the string without the repeat.
        let tools = declared(
            "f",
            value!({"type": "object", "properties": {"city": {"type": "string"}}}),
        );
        let output = format!("{head}{}", separated("<city>A</city><city>B"));
        let read = |pieces: &[&str]| {
            drive_to(
                &mut Engine::new(minimax_m3(), tools.clone()),
                "",
                pieces,
                EngineFinish::Stop,
            )
        };
        crate::testing::the_same_at_every_cut(read, &output);
        let events = read(&[&output]);
        assert_eq!(arguments_of(&events, 0), r#"{"city": "A"}"#);
        assert_eq!(endings(&events), [(0, CallEnd::Stop)]);
        assert_eq!(
            malformed(&events),
            [
                (String::new(), MalformedReason::KeyWrittenTwice),
                (String::new(), MalformedReason::OpenAtTheStop),
            ]
        );
    }

    /// A tool whose parameters are declared as a list, not an object, declares no parameter by
    /// name: the arguments of a call are an object, so an `<item>` element inside a parameter
    /// read as a string stays text of that string, never a parameter of its own that ends it,
    /// and every element is kept, tags and all.
    #[test]
    fn a_tool_whose_parameters_are_a_list_keeps_every_item_as_text() {
        let sep = SEPARATOR;
        let read = |pieces: &[&str]| {
            run_with(
                declared(
                    "search_recipes",
                    value!({"type": "array", "items": {"type": "string"}}),
                ),
                "",
                pieces,
            )
        };
        let output = format!(
            "</mm:think>{sep}<tool_call>\n{sep}<invoke name=\"search_recipes\">{sep}<ingredients>\
             {sep}<item>chicken{sep}</item>{sep}<item>bell peppers{sep}</item>{sep}<item>onions\
             {sep}</item>{sep}<item>tomatoes{sep}</item>{sep}</ingredients>{sep}</invoke>\n\
             {sep}</tool_call>"
        );
        let said = crate::testing::the_same_at_every_cut(read, &output);
        let events = read(&[&output]);
        assert_eq!(
            said.calls,
            [("search_recipes".to_string(), arguments_of(&events, 0))]
        );
        assert_eq!(
            arguments(&events),
            value!({
                "ingredients": "<item>chicken</item><item>bell peppers</item><item>onions</item>\
                                <item>tomatoes</item>"
            })
        );
        assert_eq!(endings(&events), [(0, CallEnd::Closed)]);
    }
}
