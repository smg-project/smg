//! A checkpoint whose tokenizer configuration sets `sanitize_control_tokens`:
//! the special tokens the template writes are tokens, the same spellings in
//! the text of a message are text, and every other added token reads as the
//! flat encode reads it.

use std::{cell::Cell, collections::HashMap, fs};

use serde_json::json;
use tempfile::TempDir;

use super::super::sanitized::{
    aligned_steps, next_mark, seams_of, unspelled_renders, Found, MarkWalk,
};
use crate::{
    chat_template::ChatTemplateParams,
    traits::{Decoder as _, Encoder as _, PromptEncoding, Tokenizer as _},
    HuggingFaceTokenizer,
};

/// Four special tokens (ids 1 to 4) and one added token that is not special
/// and is matched after normalization (id 5), over a pipeline that
/// normalizes. `SPECIAL_RSTRIP` and `OTHER_NORMALIZED` are replaced per case.
const TOKENIZER_JSON: &str = r#"{
    "version": "1.0", "truncation": null, "padding": null,
    "added_tokens": [
        {"id": 1, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 2, "content": "<e>", "single_word": false, "lstrip": false, "rstrip": SPECIAL_RSTRIP, "normalized": false, "special": true},
        {"id": 3, "content": "<t>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 4, "content": "<k>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 5, "content": "ab", "single_word": false, "lstrip": false, "rstrip": false, "normalized": OTHER_NORMALIZED, "special": false}],
    "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "_"},
    "pre_tokenizer": null, "post_processor": null, "decoder": {"type": "Fuse"},
    "model": {"type": "BPE", "dropout": null, "unk_token": "<unk>", "continuing_subword_prefix": null,
        "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
        "vocab": {"<unk>": 0, "<s>": 1, "<e>": 2, "<t>": 3, "<k>": 4, "ab": 5, "<": 6, ">": 7, "s": 8,
            "e": 9, "t": 10, "k": 11, "a": 12, "b": 13, "_": 14, "U": 15, "A": 16, "x": 17},
        "merges": []}
}"#;

/// Every turn is its label, the turn start, the text and the turn end.
const TEMPLATE: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{{ message['content'] }}<e>{% endfor %}";

/// The ids around the text of the user turn in every prompt of [`render`].
const BEFORE: [u32; 3] = [1, 15, 3];
const AFTER: [u32; 5] = [2, 16, 3, 17, 2];

struct Checkpoint {
    _dir: TempDir,
    tokenizer: HuggingFaceTokenizer,
    /// The conversion as the reference library reads a text alone with its
    /// special tokens encoded as text.
    reference: tokenizers::Tokenizer,
}

fn checkpoint(switch: Option<bool>, special_rstrip: bool, other_normalized: bool) -> Checkpoint {
    checkpoint_of(TEMPLATE, switch, special_rstrip, other_normalized)
}

/// [`checkpoint`] with `template` as the template of the folder.
fn checkpoint_of(
    template: &str,
    switch: Option<bool>,
    special_rstrip: bool,
    other_normalized: bool,
) -> Checkpoint {
    let conversion = TOKENIZER_JSON
        .replace("SPECIAL_RSTRIP", &special_rstrip.to_string())
        .replace("OTHER_NORMALIZED", &other_normalized.to_string());
    checkpoint_from(template, switch, &conversion)
}

/// A checkpoint of `conversion`, a tokenizer file, with `template` as the
/// template of the folder.
fn checkpoint_from(template: &str, switch: Option<bool>, conversion: &str) -> Checkpoint {
    let dir = TempDir::new().unwrap();
    let file = dir.path().join("tokenizer.json");
    fs::write(&file, conversion).unwrap();
    fs::write(dir.path().join("chat_template.jinja"), template).unwrap();
    let mut config = json!({"bos_token": "<s>", "eos_token": "<e>", "unk_token": "<unk>"});
    if let Some(switch) = switch {
        config["sanitize_control_tokens"] = json!(switch);
    }
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let tokenizer = HuggingFaceTokenizer::from_file(file.to_str().unwrap()).unwrap();
    let mut reference = tokenizers::Tokenizer::from_file(&file).unwrap();
    reference.set_encode_special_tokens(true);
    Checkpoint {
        _dir: dir,
        tokenizer,
        reference,
    }
}

/// [`checkpoint`] under the switch over a vocabulary the direct path takes:
/// byte fallback with a token for every byte, the word marker for a space.
#[cfg(not(feature = "tokenizers-v1"))]
fn direct_checkpoint() -> Checkpoint {
    let conversion = TOKENIZER_JSON
        .replace("SPECIAL_RSTRIP", "false")
        .replace("OTHER_NORMALIZED", "true");
    let mut conversion: serde_json::Value = serde_json::from_str(&conversion).unwrap();
    conversion["normalizer"]["content"] = json!("\u{2581}");
    let model = &mut conversion["model"];
    model["byte_fallback"] = json!(true);
    let vocab = model["vocab"].as_object_mut().unwrap();
    vocab.remove("_");
    vocab.insert("\u{2581}".to_string(), json!(14));
    for byte in 0..=255u32 {
        vocab.insert(format!("<0x{byte:02X}>"), json!(18 + byte));
    }
    checkpoint_from(TEMPLATE, Some(true), &conversion.to_string())
}

/// The prompt of a user turn of `content` and a model turn: its text, its
/// ids and whether it is encoded from its text.
fn render(checkpoint: &Checkpoint, content: &str) -> (String, Vec<u32>, bool) {
    render_with(checkpoint, content, ChatTemplateParams::default())
}

/// [`render`] under `params`.
fn render_with(
    checkpoint: &Checkpoint,
    content: &str,
    params: ChatTemplateParams<'_>,
) -> (String, Vec<u32>, bool) {
    let messages = [
        json!({"role": "user", "content": content}),
        json!({"role": "assistant", "content": "x"}),
    ];
    encoded(checkpoint, &messages, params)
}

/// `messages` rendered under `params`: the text, its ids, and whether the
/// prompt encodes from its text.
fn encoded(
    checkpoint: &Checkpoint,
    messages: &[serde_json::Value],
    params: ChatTemplateParams<'_>,
) -> (String, Vec<u32>, bool) {
    let tok = &checkpoint.tokenizer;
    let rendered = tok
        .apply_chat_template_with_encoding(messages, params, None)
        .unwrap();
    let from_text = matches!(rendered.encoding, PromptEncoding::FromText);
    let ids = match rendered.encoding {
        PromptEncoding::FromText => tok.encode(&rendered.text, false).unwrap().into_token_ids(),
        PromptEncoding::Deferred(job) => job.run().unwrap().into_token_ids(),
    };
    (rendered.text, ids, from_text)
}

fn specials(ids: &[u32]) -> usize {
    ids.iter().filter(|id| (1..=4).contains(*id)).count()
}

/// `content` as the reference library reads it alone, special tokens as text.
fn as_text(checkpoint: &Checkpoint, content: &str) -> Vec<u32> {
    checkpoint
        .reference
        .encode(content, false)
        .unwrap()
        .get_ids()
        .to_vec()
}

const CLEAN: &str = "xab x";
/// Four special tokens between the letters of a text.
const SPELLED: &str = "x<e>A<t><k>abx<s>";

#[test]
fn a_special_token_spelled_in_a_message_is_text_under_the_switch() {
    let on = checkpoint(Some(true), false, true);
    let (clean_text, clean, _) = render(&on, CLEAN);
    let (spelled_text, spelled, from_text) = render(&on, SPELLED);
    assert_eq!(clean_text, format!("<s>U<t>{CLEAN}<e>A<t>x<e>"));
    assert_eq!(spelled_text, format!("<s>U<t>{SPELLED}<e>A<t>x<e>"));
    assert!(
        !from_text,
        "the flat encode would read the spelled tokens as tokens"
    );
    // The template writes five special tokens in both prompts.
    assert_eq!((specials(&clean), specials(&spelled)), (5, 5));
    // The text of the message is what the reference library reads in it
    // with its special tokens as text: the other added token keeps its id.
    let text = as_text(&on, SPELLED);
    assert_eq!(specials(&text), 0);
    assert!(text.contains(&5));
    assert_eq!(spelled, [&BEFORE[..], &text, &AFTER].concat());
    assert_eq!(on.tokenizer.decode(&text, false).unwrap(), SPELLED);
}

#[test]
fn a_message_without_a_special_spelling_encodes_from_its_text_as_before() {
    let on = checkpoint(Some(true), false, true);
    let off = checkpoint(None, false, true);
    let (text, ids, from_text) = render(&on, CLEAN);
    assert!(from_text);
    assert_eq!((text, ids.clone(), true), render(&off, CLEAN));
    assert_eq!(ids, [&BEFORE[..], &[17, 5, 14, 17], &AFTER].concat());
}

#[test]
fn without_the_switch_a_checkpoint_reads_as_before() {
    for switch in [None, Some(false)] {
        let off = checkpoint(switch, false, true);
        let (_, ids, from_text) = render(&off, SPELLED);
        assert!(from_text);
        // The four spelled tokens are read as tokens beside the template's.
        assert_eq!(specials(&ids), 9);
    }
}

/// A special token with a flag is read by the flat encode otherwise than
/// alone and as it stands: the load leaves the templates as they are.
#[test]
fn a_flag_on_a_special_token_leaves_the_templates_as_they_are() {
    let on = checkpoint(Some(true), true, true);
    let off = checkpoint(None, true, true);
    let spelled = render(&on, SPELLED);
    assert!(spelled.2);
    assert_eq!(spelled, render(&off, SPELLED));
}

/// An added token that is not special and is matched in the raw text shares
/// that pass with the special tokens: where they stand at the controls alone,
/// the prompt is encoded from its text, to the ids of the flat encode.
#[test]
fn another_added_token_of_the_raw_text_leaves_a_clean_prompt_encoded_from_its_text() {
    let on = checkpoint(Some(true), false, false);
    let off = checkpoint(None, false, false);
    let (text, ids, from_text) = render(&on, CLEAN);
    assert!(from_text);
    assert_eq!((text, ids.clone(), true), render(&off, CLEAN));
    assert_eq!(ids, [&BEFORE[..], &[17, 5, 14, 17], &AFTER].concat());
}

/// Beside such a token a special token spelled in a message is still text,
/// encoded by segments, and the other added token keeps its id.
#[test]
fn another_added_token_of_the_raw_text_leaves_a_spelled_special_token_text() {
    let on = checkpoint(Some(true), false, false);
    let (_, spelled, from_text) = render(&on, SPELLED);
    assert!(!from_text);
    assert_eq!(specials(&spelled), 5);
    assert_eq!(
        spelled,
        [&BEFORE[..], &as_text(&on, SPELLED), &AFTER].concat()
    );
}

/// An added token of the raw text that crosses a control (`x<` over the
/// `x<e>` that ends each turn) is read by the flat encode in place of the
/// control. A message that spells no special token reads as without the
/// switch all the same: its prompt is encoded from its text.
#[test]
fn an_added_token_that_crosses_a_control_reads_as_without_the_switch() {
    let conversion = TOKENIZER_JSON
        .replace("SPECIAL_RSTRIP", "false")
        .replace("OTHER_NORMALIZED", "false")
        .replace(
            r#""special": false}]"#,
            r#""special": false}, {"id": 18, "content": "x<", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false}]"#,
        );
    let on = checkpoint_from(TEMPLATE, Some(true), &conversion);
    let off = checkpoint_from(TEMPLATE, None, &conversion);
    let (text, ids, from_text) = render(&on, CLEAN);
    assert!(from_text);
    assert_eq!((text, ids, from_text), render(&off, CLEAN));
}

/// An added token of the raw text that is not special and carries a flag is
/// read by the flat encode otherwise than the matcher of the raw text reads
/// it: the load leaves the templates as they are.
#[test]
fn a_flag_on_another_added_token_of_the_raw_text_leaves_the_templates_as_they_are() {
    let flagged = |switch| {
        let conversion = TOKENIZER_JSON
            .replace("SPECIAL_RSTRIP", "false")
            .replace("OTHER_NORMALIZED", "false")
            .replace(
                r#""content": "ab", "single_word": false"#,
                r#""content": "ab", "single_word": true"#,
            );
        checkpoint_from(TEMPLATE, switch, &conversion)
    };
    let spelled = render(&flagged(Some(true)), SPELLED);
    assert!(spelled.2);
    assert_eq!(spelled, render(&flagged(None), SPELLED));
}

/// [`TEMPLATE`] with the labels of the two roles exchanged.
const RELABELLED: &str = "{{ bos_token }}{% for message in messages %}{{ 'A' if message['role'] == 'user' else 'U' }}<t>{{ message['content'] }}<e>{% endfor %}";

/// [`TEMPLATE`] with the turn start bound to a name and written by it.
const BOUND: &str = "{% set turn = '<{}>'.format('t') %}{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}{{ turn }}{{ message['content'] }}<e>{% endfor %}";

/// [`TEMPLATE`] behind a comparison whose code spells a special token.
const COMPARES: &str = "{% set s = 2 %}{% set shown = 1 <s> 0 %}{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{{ message['content'] }}<e>{% endfor %}";

/// A template set after the load takes the marks as the one of the folder
/// did at load.
#[test]
fn a_template_set_later_reads_a_spelled_special_token_as_text() {
    let mut set_later = checkpoint(Some(true), false, true);
    set_later
        .tokenizer
        .set_chat_template(RELABELLED.to_string())
        .unwrap();
    let own = checkpoint_of(RELABELLED, Some(true), false, true);
    let spelled = render(&set_later, SPELLED);
    assert!(!spelled.2);
    assert_eq!(specials(&spelled.1), 5);
    assert_eq!(spelled, render(&own, SPELLED));
    assert_eq!(render(&set_later, CLEAN), render(&own, CLEAN));
}

/// `template` under the switch, as the template of the folder and set after
/// the load alike: a request that spells no special token reads as without
/// the switch, and the four [`SPELLED`] spells read as text in the prompt the
/// template writes without it.
fn takes_the_switch(template: &str) {
    let off = checkpoint_of(template, None, false, true);
    let on = checkpoint_of(template, Some(true), false, true);
    let mut set_later = checkpoint(Some(true), false, true);
    set_later
        .tokenizer
        .set_chat_template(template.to_string())
        .unwrap();
    assert_eq!(render(&on, CLEAN), render(&off, CLEAN));
    let (text, ids, _) = render(&on, SPELLED);
    let (off_text, off_ids, _) = render(&off, SPELLED);
    assert_eq!(text, off_text);
    assert_eq!(specials(&ids) + 4, specials(&off_ids));
    for content in [CLEAN, SPELLED] {
        assert_eq!(render(&set_later, content), render(&on, content));
    }
}

/// A template that binds a special token to a name writes it by its id.
#[test]
fn a_template_that_binds_a_special_token_takes_the_switch() {
    takes_the_switch(BOUND);
}

/// A special spelling in the code of a template is no request text.
#[test]
fn a_special_spelling_in_the_code_of_a_template_takes_the_switch() {
    takes_the_switch(COMPARES);
}

/// [`TEMPLATE`] with a mark of its own before a text that holds `<k>`.
const TESTS: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{% if '<k>' in message['content'] %}k{% endif %}{{ message['content'] }}<e>{% endfor %}";

/// [`TEMPLATE`] writing the text of a message up to its first `<k>`.
const SPLITS: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{{ message['content'].split('<k>')[0] }}<e>{% endfor %}";

/// A template that looks for a special token in the text of a message finds
/// it there in both renders.
#[test]
fn a_template_that_tests_for_a_special_token_takes_the_switch() {
    takes_the_switch(TESTS);
    let on = checkpoint_of(TESTS, Some(true), false, true);
    let (text, _, _) = render(&on, SPELLED);
    assert_eq!(text, format!("<s>U<t>k{SPELLED}<e>A<t>x<e>"));
}

/// A template that cuts the text of a message at a special token it spells
/// leaves a mark of that text alone: a spelling that stands whole between
/// its two marks still reads as text, and the tokens the template writes
/// keep their ids.
#[test]
fn a_spelling_whole_between_its_marks_reads_as_text_in_a_cut_string() {
    let off = checkpoint_of(SPLITS, None, false, true);
    let on = checkpoint_of(SPLITS, Some(true), false, true);
    let mut set_later = checkpoint(Some(true), false, true);
    set_later
        .tokenizer
        .set_chat_template(SPLITS.to_string())
        .unwrap();
    assert_eq!(render(&on, CLEAN), render(&off, CLEAN));
    let read = (
        "<s>U<t>x<e>A<t><e>A<t>x<e>".to_string(),
        [&BEFORE[..], &as_text(&on, "x<e>A<t>"), &AFTER].concat(),
        false,
    );
    assert_eq!(render(&on, SPELLED), read);
    assert_eq!(render(&set_later, SPELLED), read);
}

/// A template that writes the text of the first message up to its first
/// `>` and the `>` itself.
const CUTS_BEHIND_A_TOKEN: &str = "<t>{{ messages[0]['content'].split('>')[0] ~ '>' }}";

/// A template that cuts a string right behind a special token it spells
/// cuts the close mark of that spelling away: the token reads as text all
/// the same, and the token the template writes keeps its id. A text that
/// spells no special token reads as without the switch.
#[test]
fn a_spelling_whose_close_mark_is_cut_reads_as_text() {
    let on = checkpoint_of(CUTS_BEHIND_A_TOKEN, Some(true), false, true);
    let off = checkpoint_of(CUTS_BEHIND_A_TOKEN, None, false, true);
    let (text, ids, from_text) = render(&on, "<t>x");
    assert_eq!(text, "<t><t>");
    assert!(!from_text);
    assert_eq!(ids, [&[3][..], &as_text(&on, "<t>")].concat());
    assert_eq!(render(&on, "<t"), render(&off, "<t"));
}

/// A template that writes a string twice, one copy cut right behind a
/// special token it spells, reads that token as text in both copies,
/// whichever copy comes first: the close mark of one copy does not stand
/// for the other.
#[test]
fn a_spelling_cut_in_one_copy_of_a_string_reads_as_text_beside_a_whole_copy() {
    for (template, read) in [
        (
            "{{ messages[0]['content'].split('>')[0] ~ '>' }}{{ messages[0]['content'] }}",
            "<t><t>x",
        ),
        (
            "{{ messages[0]['content'] }}{{ messages[0]['content'].split('>')[0] ~ '>' }}",
            "<t>x<t>",
        ),
    ] {
        let on = checkpoint_of(template, Some(true), false, true);
        let (text, ids, from_text) = render(&on, "<t>x");
        assert_eq!(text, read);
        assert!(!from_text);
        assert_eq!(ids, as_text(&on, read), "{template}");
    }
}

/// A request that spells a special token, under a template whose render
/// keeps no mark of the spelling: the prompt reads as text.
#[test]
fn a_spelling_the_render_keeps_no_mark_of_reads_as_text() {
    let on = checkpoint_of(
        "{{ messages[0]['content'] | trim('0123456789abcdefghijklmnopqrstuvwxyz') }}",
        Some(true),
        false,
        true,
    );
    let (text, ids, _) = render(&on, "<t>");
    assert_eq!(text, "<t>");
    assert_eq!(ids, as_text(&on, "<t>"));
}

/// A template token beside a spelling of the same token that the render
/// keeps no mark of: the prompt holds that token once more than the render
/// with the spelling taken out, so the prompt reads as text.
#[test]
fn a_template_token_beside_an_unmarked_spelling_of_it_reads_as_text() {
    let on = checkpoint_of(
        "<t>{{ messages[0]['content'] | trim('0123456789abcdefghijklmnopqrstuvwxyz') }}",
        Some(true),
        false,
        true,
    );
    let (text, ids, _) = render(&on, "<t>");
    assert_eq!(text, "<t><t>");
    assert_eq!(ids, as_text(&on, "<t><t>"));
}

/// A request that spells a special token in a message the template does not
/// print: the prompt holds no spelling, so the template's own token keeps its
/// control id; one more render tells it, and none runs for a spelling the
/// render keeps a mark of.
#[test]
fn a_spelling_the_template_does_not_print_leaves_its_tokens_controls() {
    let on = checkpoint_of("<t>{{ messages[-1]['content'] }}", Some(true), false, true);
    let unprinted = [
        json!({"role": "user", "content": "<t>"}),
        json!({"role": "assistant", "content": "x"}),
    ];
    let before = unspelled_renders();
    let (text, ids, from_text) = encoded(&on, &unprinted, ChatTemplateParams::default());
    assert_eq!(text, "<t>x");
    assert!(from_text);
    assert_eq!(specials(&ids), 1);
    assert_eq!(unspelled_renders() - before, 1);
    let printed = [
        json!({"role": "user", "content": "x"}),
        json!({"role": "assistant", "content": "<t>"}),
    ];
    encoded(&on, &printed, ChatTemplateParams::default());
    assert_eq!(unspelled_renders() - before, 1);
}

/// A template that writes the text of the first message up to its first
/// `<e>` and an `<e>` of its own.
const CUTS_AT_A_TOKEN: &str = "{{ messages[0]['content'].split('<e>')[0] }}<e>";

/// A template that cuts a string at a special token it spells and writes a
/// token of that kind right behind the cut leaves the open mark of the cut
/// spelling alone right ahead of its own token, as a template that keeps
/// the string up to the end of that spelling leaves it: no mark tells the
/// two apart, and the token reads as text.
#[test]
fn a_token_the_template_writes_right_behind_a_cut_at_its_spelling_reads_as_text() {
    let on = checkpoint_of(CUTS_AT_A_TOKEN, Some(true), false, true);
    let off = checkpoint_of(CUTS_AT_A_TOKEN, None, false, true);
    let (text, ids, from_text) = render(&on, "x<e>x");
    assert_eq!(text, "x<e>");
    assert!(!from_text);
    assert_eq!(ids, as_text(&on, "x<e>"));
    assert_eq!(render(&off, "x<e>x").1, [17, 2]);
}

/// A template that writes what follows the first `<k>` of each message,
/// trimmed.
const TRIMS_BEHIND_A_CUT: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{{ message['content'].split('<k>')[-1] | trim }}<e>{% endfor %}";

/// A template that trims what follows a cut at a spelling leaves the
/// whitespace behind the close mark of each message in the marked render,
/// and the compare moves every mark back across it: it passes each mark and
/// each drop once, so twice the messages take about twice the steps.
#[test]
fn a_compare_across_trimmed_whitespace_passes_each_mark_once() {
    let on = checkpoint_of(TRIMS_BEHIND_A_CUT, Some(true), false, true);
    let steps = |count: usize| {
        let messages = vec![json!({"role": "user", "content": "x<k> x"}); count];
        let before = aligned_steps();
        on.tokenizer
            .apply_chat_template_with_encoding(&messages, ChatTemplateParams::default(), None)
            .unwrap();
        aligned_steps() - before
    };
    let [one, two, four] = [64, 128, 256].map(steps);
    // A mark and a drop each message, every one of them read.
    assert!(one >= 2 * 64, "{one}");
    assert!(two < 3 * one && four < 3 * two, "{one}, {two}, {four}");
}

/// [`TRIMS_BEHIND_A_CUT`] where a spelling stands behind the trimmed
/// whitespace: the moved marks still pair around it, and the `<e>` the
/// template writes right behind it keeps its id.
#[test]
fn a_spelling_behind_trimmed_whitespace_reads_as_text() {
    let on = checkpoint_of(TRIMS_BEHIND_A_CUT, Some(true), false, true);
    let off = checkpoint_of(TRIMS_BEHIND_A_CUT, None, false, true);
    let (text, ids, from_text) = render(&on, "a<k> <e>");
    let (off_text, off_ids, _) = render(&off, "a<k> <e>");
    assert_eq!(text, off_text);
    assert!(!from_text);
    assert_eq!(specials(&ids) + 1, specials(&off_ids));
    assert_eq!(ids.iter().filter(|&&id| id == 2).count(), 2);
}

/// A template that writes the first string where it is `<t>` alone, and
/// else a `<t>` of its own, a space and what follows the first `<t>`.
const WRITES_A_TOKEN_AHEAD_OF_A_SPACE: &str =
    "{% set c = messages[0]['content'] %}{{ c if c == '<t>' else '<t> ' ~ c.split('<t>')[1] }}";

/// No trim leaves whitespace between a mark and the spelling it marks: the
/// renders part there, and the spelling reads as text.
#[test]
fn whitespace_ahead_of_a_close_mark_parts_the_renders() {
    let on = checkpoint_of(WRITES_A_TOKEN_AHEAD_OF_A_SPACE, Some(true), false, true);
    let (text, ids, from_text) = render(&on, "<t>");
    assert_eq!(text, "<t>");
    assert!(!from_text);
    assert_eq!(ids, as_text(&on, "<t>"));
}

/// [`WRITES_A_TOKEN_AHEAD_OF_A_SPACE`] with a space behind the rest it cut.
const WRITES_A_TOKEN_AHEAD_OF_TWO_SPACES: &str =
    "{% set c = messages[0]['content'] %}{{ c if c == '<t>' else '<t> ' ~ c.split('<t>')[1] ~ ' ' }}";

/// Whitespace on both sides of a close mark, dropped at once, still stands
/// between that mark and the spelling it marks: the renders part.
#[test]
fn whitespace_on_both_sides_of_a_close_mark_parts_the_renders() {
    let on = checkpoint_of(WRITES_A_TOKEN_AHEAD_OF_TWO_SPACES, Some(true), false, true);
    let (text, ids, from_text) = render(&on, "<t>");
    assert_eq!(text, "<t>");
    assert!(!from_text);
    assert_eq!(ids, as_text(&on, "<t>"));
}

/// A template that writes what the first message holds ahead of its first
/// `<e>`, trimmed, between line breaks of its own and ahead of its own `<e>`.
const WRITES_A_CUT_BETWEEN_LINE_BREAKS: &str =
    "<t>\n{{ messages[0]['content'].split('<e>')[0] | trim }}\n<e>";

/// The open mark of the cut spelling stands between the line break the trim
/// left and the one the template writes: the compare drops the line break
/// ahead of the mark, so the tokens the template writes keep their ids.
#[test]
fn whitespace_on_both_sides_of_an_open_mark_drops_ahead_of_it() {
    let on = checkpoint_of(WRITES_A_CUT_BETWEEN_LINE_BREAKS, Some(true), false, true);
    let off = checkpoint_of(WRITES_A_CUT_BETWEEN_LINE_BREAKS, None, false, true);
    assert_eq!(render(&on, "x\n<e>y"), render(&off, "x\n<e>y"));
}

/// A template that joins the strings of the first message and writes what
/// follows the last `<t>` they spell, between a `<s>` and an `<e>` of its own.
const JOINS_AND_CUTS: &str = "<s>{{ (messages[0]['content'] | join).split('<t>')[-1] }}<e>";

/// A token neighbouring strings spell together stands whole between its two
/// marks, so a template that joins the strings meets it whole: a cut at it
/// leaves the renders alike, and the tokens the template writes keep their
/// ids.
#[test]
fn a_template_that_joins_the_strings_and_cuts_at_a_glued_token_keeps_its_own() {
    let on = checkpoint_of(JOINS_AND_CUTS, Some(true), false, true);
    let messages = [json!({"role": "user", "content": ["x<t", ">y"]})];
    let (text, ids, _) = encoded(&on, &messages, ChatTemplateParams::default());
    assert_eq!(text, "<s>y<e>");
    assert_eq!(specials(&ids), 2);
}

/// [`TEMPLATE`] with every turn written by a macro an output calls.
const WRITES_BY_A_MACRO: &str = "{% macro turn(message) %}{{ ('U' if message['role'] == 'user' else 'A') ~ '<t>' }}{{ message['content'] }}<e>{% endmacro %}{{ bos_token }}{% for message in messages %}{{ turn(message) }}{% endfor %}";

/// What a macro writes is written where every call of it is an output: its
/// special tokens take the marks.
#[test]
fn a_macro_called_by_outputs_alone_takes_the_marks() {
    let by_a_macro = checkpoint_of(WRITES_BY_A_MACRO, Some(true), false, true);
    let own = checkpoint(Some(true), false, true);
    let spelled = render(&by_a_macro, SPELLED);
    assert!(!spelled.2);
    assert_eq!(specials(&spelled.1), 5);
    assert_eq!(spelled, render(&own, SPELLED));
    assert_eq!(render(&by_a_macro, CLEAN), render(&own, CLEAN));
}

/// [`TEMPLATE`] with the label chosen by the length of the turn start a
/// macro writes.
const MEASURES_A_MACRO: &str = "{% macro turn() %}{{ '<t>' }}{% endmacro %}{{ bos_token }}{% for message in messages %}{{ 'U' if turn() | length == 3 else 'A' }}{{ turn() }}{{ message['content'] }}<e>{% endfor %}";

/// [`TEMPLATE`] with the label chosen by the length of the turn start a
/// `set` block holds as its text.
const MEASURES_A_BLOCK: &str = "{% set turn %}<t>{% endset %}{{ bos_token }}{% for message in messages %}{{ 'U' if turn | length == 3 else 'A' }}{{ turn }}{{ message['content'] }}<e>{% endfor %}";

/// What a macro writes is the value of its call, and a `set` block holds
/// its text as a value: a template that measures either measures the
/// special token as the template wrote it.
#[test]
fn a_template_that_reads_what_a_body_writes_takes_the_switch() {
    takes_the_switch(MEASURES_A_MACRO);
    takes_the_switch(MEASURES_A_BLOCK);
}

/// [`TEMPLATE`] with the label chosen by the length of the first special
/// token.
const MEASURES_A_NAME: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if bos_token | length == 3 else 'A' }}<t>{{ message['content'] }}<e>{% endfor %}";

/// The render gives the special tokens by name as they are spelled.
#[test]
fn a_template_that_reads_a_special_token_by_its_name_takes_the_switch() {
    takes_the_switch(MEASURES_A_NAME);
}

/// [`TEMPLATE`] with the turn start put together at the render.
const BUILDS: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}{{ '<' + 't' + '>' }}{{ message['content'] }}<e>{% endfor %}";

/// A special token a template puts together at the render is no request
/// text: it keeps its id.
#[test]
fn a_template_that_builds_a_special_token_at_the_render_takes_the_switch() {
    takes_the_switch(BUILDS);
    let on = checkpoint_of(BUILDS, Some(true), false, true);
    let (_, clean, from_text) = render(&on, CLEAN);
    assert!(from_text);
    assert_eq!(specials(&clean), 5);
}

/// [`TEMPLATE`] with a special token put together behind a flag of the
/// request, in a branch no probe conversation takes.
const BUILDS_BEHIND_A_FLAG: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{{ message['content'] }}<e>{% endfor %}{% if extra_control %}{{ '<{}>'.format('k') }}{% endif %}";

/// A special token put together behind a flag of the request keeps its id
/// beside the spellings of the request, which read as text.
#[test]
fn a_template_that_builds_a_special_token_behind_a_flag_takes_the_switch() {
    let flag = HashMap::from([("extra_control".to_owned(), json!(true))]);
    let flagged = |checkpoint: &Checkpoint, content: &str| {
        let params = ChatTemplateParams {
            template_kwargs: Some(&flag),
            ..Default::default()
        };
        render_with(checkpoint, content, params)
    };
    let on = checkpoint_of(BUILDS_BEHIND_A_FLAG, Some(true), false, true);
    let off = checkpoint_of(BUILDS_BEHIND_A_FLAG, None, false, true);
    assert_eq!(flagged(&on, CLEAN), flagged(&off, CLEAN));
    let (text, ids, _) = flagged(&on, SPELLED);
    let (off_text, off_ids, _) = flagged(&off, SPELLED);
    assert!(text.ends_with("<e><k>"));
    assert_eq!(text, off_text);
    assert_eq!(specials(&ids) + 4, specials(&off_ids));
    takes_the_switch(BUILDS_BEHIND_A_FLAG);
}

/// [`TEMPLATE`] with a number drawn afresh behind the label of every turn.
const DRAWS: &str = "{{ bos_token }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}{{ range(1000) | random }}<t>{{ message['content'] }}<e>{% endfor %}";

/// A template that draws writes other bytes at each render. The two renders
/// of one request draw alike, so it takes the switch: but for the drawn
/// numbers its prompts are those of [`TEMPLATE`].
#[test]
fn a_template_that_draws_takes_the_switch() {
    takes_the_switch_but_for_its_digits(DRAWS);
}

/// [`TEMPLATE`] behind the nanoseconds of the instant of the render.
const WRITES_THE_INSTANT: &str = "{{ bos_token }}{{ strftime_now('%f') }}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{{ message['content'] }}<e>{% endfor %}";

/// The two renders of one request write one instant, so a template that
/// writes the time takes the switch.
#[test]
fn a_template_that_writes_the_time_takes_the_switch() {
    takes_the_switch_but_for_its_digits(WRITES_THE_INSTANT);
}

/// `template`, which writes digits of its own into [`TEMPLATE`], under the
/// switch: but for those digits its prompts are those of [`TEMPLATE`].
fn takes_the_switch_but_for_its_digits(template: &str) {
    let own = checkpoint(Some(true), false, true);
    let on = checkpoint_of(template, Some(true), false, true);
    let mut set_later = checkpoint(Some(true), false, true);
    set_later
        .tokenizer
        .set_chat_template(template.to_string())
        .unwrap();
    // No digit is in the vocabulary: each is read as the unknown token.
    let undrawn = |(text, ids, from_text): (String, Vec<u32>, bool)| {
        let text = text.replace(|c: char| c.is_ascii_digit(), "");
        let ids: Vec<u32> = ids.into_iter().filter(|id| *id != 0).collect();
        (text, ids, from_text)
    };
    for content in [CLEAN, SPELLED] {
        let expected = render(&own, content);
        assert_eq!(undrawn(render(&on, content)), expected);
        assert_eq!(undrawn(render(&set_later, content)), expected);
    }
}

/// [`TEMPLATE`] behind the description and the parameter names of every
/// tool and the text of every document.
const WRITES_TOOLS_AND_DOCUMENTS: &str = "{{ bos_token }}{% for tool in tools or [] %}{{ tool['function']['description'] }}{% for name in tool['function']['parameters']['properties'] %}{{ name }}{% endfor %}<e>{% endfor %}{% for document in documents or [] %}{{ document['text'] }}<e>{% endfor %}{% for message in messages %}{{ 'U' if message['role'] == 'user' else 'A' }}<t>{{ message['content'] }}<e>{% endfor %}";

/// A special token a tool spells (in a text or a key) or a document spells
/// reads as text, as one a message spells.
#[test]
fn a_special_token_spelled_in_a_tool_or_a_document_is_text_under_the_switch() {
    let on = checkpoint_of(WRITES_TOOLS_AND_DOCUMENTS, Some(true), false, true);
    let off = checkpoint_of(WRITES_TOOLS_AND_DOCUMENTS, None, false, true);
    let tools = [json!({"type": "function", "function": {
        "name": "f",
        "description": SPELLED,
        "parameters": {"type": "object", "properties": {SPELLED: {"type": "string"}}},
    }})];
    let documents = [json!({"text": SPELLED})];
    let with = |checkpoint: &Checkpoint, tools: Option<&[serde_json::Value]>, documents| {
        let params = ChatTemplateParams {
            tools,
            documents,
            ..Default::default()
        };
        render_with(checkpoint, CLEAN, params)
    };
    for (tools, documents, spelled) in
        [(Some(&tools[..]), None, 8), (None, Some(&documents[..]), 4)]
    {
        let (text, ids, _) = with(&on, tools, documents);
        let (off_text, off_ids, _) = with(&off, tools, documents);
        assert_eq!(text, off_text);
        assert!(text.contains(SPELLED));
        assert_eq!(specials(&ids) + spelled, specials(&off_ids));
    }
    let clean_tools = [json!({"type": "function", "function": {
        "name": "f",
        "description": CLEAN,
        "parameters": {"type": "object", "properties": {}},
    }})];
    assert_eq!(
        with(&on, Some(&clean_tools[..]), Some(&documents[..0])),
        with(&off, Some(&clean_tools[..]), Some(&documents[..0])),
    );
}

/// [`TEMPLATE`] cut down to a slice of the first message that holds no whole
/// mark of a marked spelling.
const SLICES: &str = "{{ bos_token }}{{ messages[0]['content'][18:30] }}";

/// Where the two renders part beyond the marks (a template that cuts a mark
/// of a request string), every special token of the prompt reads as text,
/// one the template writes included, so the prompt reads without its
/// controls, where the template cuts the spelling away as well; a request
/// that spells none reads as without the switch.
#[test]
fn where_the_renders_part_a_spelled_special_token_reads_as_text_in_the_whole_prompt() {
    let on = checkpoint_of(SLICES, Some(true), false, true);
    let off = checkpoint_of(SLICES, None, false, true);
    assert_eq!(render(&on, CLEAN), render(&off, CLEAN));
    // The template cuts the spelling away, and the renders part all the same.
    let (text, ids, from_text) = render(&on, "x<k>y");
    assert_eq!(text, "<s>");
    assert!(!from_text);
    assert_eq!(ids, as_text(&on, "<s>"));
    let (text, ids, from_text) = render(&on, &format!("{}<t>x", "a".repeat(18)));
    assert_eq!(text, "<s><t>x");
    assert!(!from_text);
    assert_eq!(ids, as_text(&on, "<s><t>x"));
    let (text, ids, _) = render(&on, &format!("<s>{}<t>x", "a".repeat(15)));
    assert_eq!(text, "<s><t>x");
    assert_eq!(ids, as_text(&on, "<s><t>x"));
}

/// A template set later is taken as without the switch, one that binds a
/// special token to a name included, and the switch stays: the template
/// reads as it would from the folder, a spelled special token as text.
#[test]
fn a_template_set_later_is_taken_under_the_switch() {
    let mut on = checkpoint(Some(true), false, true);
    on.tokenizer.set_chat_template(BOUND.to_string()).unwrap();
    assert!(on.tokenizer.core.sanitized.is_some());
    let loaded = checkpoint_of(BOUND, Some(true), false, true);
    let off = checkpoint_of(BOUND, None, false, true);
    assert_eq!(render(&on, CLEAN), render(&off, CLEAN));
    let spelled = render(&on, SPELLED);
    assert_eq!(spelled, render(&loaded, SPELLED));
    let (off_text, off_ids, _) = render(&off, SPELLED);
    assert!(!spelled.2);
    assert_eq!(spelled.0, off_text);
    assert!(specials(&spelled.1) < specials(&off_ids));
}

/// The text of a message goes through the direct path where the pipeline
/// has one and every other added token is matched after normalization: no
/// copy of the pipeline is made to read a spelled special token as text.
/// The opt-in v1 pipeline stands in the place of the direct path.
#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_spelled_special_token_copies_no_pipeline_on_the_direct_path() {
    let on = direct_checkpoint();
    let (_, clean, from_text) = render(&on, CLEAN);
    assert!(from_text);
    assert_eq!(clean, [&BEFORE[..], &[17, 5, 14, 17], &AFTER].concat());
    let (_, spelled, from_text) = render(&on, SPELLED);
    assert!(!from_text);
    let text = as_text(&on, SPELLED);
    assert_eq!(specials(&text), 0);
    assert!(text.contains(&5));
    assert_eq!(spelled, [&BEFORE[..], &text, &AFTER].concat());
    let core = &on.tokenizer.core;
    assert!(core.native.is_some(), "the vocabulary has a direct path");
    assert!(core.plain.get().is_none() && core.plain_after_control.get().is_none());
}

/// The seams of the pieces of an array (where a special token their text
/// spells together opens and closes) are found item by item: the steps of
/// finding them grow with the items times the log of the seams, where a scan
/// of every seam for each item grows with the items times the seams.
#[test]
fn each_item_finds_its_seams_by_a_search_of_their_ordered_list() {
    let steps = |items: usize| {
        let seams: Vec<(usize, usize)> = (0..2 * items).map(|at| (at / 2, at)).collect();
        let steps = Cell::new(0usize);
        for index in 0..items {
            let found = seams_of(&seams, index, |seam| {
                steps.set(steps.get() + 1);
                seam.0
            });
            let found: Vec<usize> = found.iter().map(|seam| seam.1).collect();
            assert_eq!(found, [2 * index, 2 * index + 1]);
        }
        steps.get()
    };
    let (small, middle, large) = (steps(1_000), steps(4_000), steps(16_000));
    // Four times the items: a little over four times the steps by a search,
    // sixteen times by a scan.
    assert!(
        middle < 8 * small && large < 8 * middle,
        "steps {small}, {middle} and {large} for 1,000, 4,000 and 16,000 items"
    );
}

/// The marks of a marked render are sought a kind at a time behind each mark:
/// a kind a search found no more of is not sought again, so the bytes the
/// searches read grow with the render, where seeking it behind every mark of
/// the other kind grows with the marks times the render.
#[test]
fn a_mark_kind_found_no_more_is_not_sought_again() {
    // `marks` marks of one kind, one every `STEP` bytes, and none of the other.
    const STEP: usize = 32;
    let read = |marks: usize| {
        let len = marks * STEP;
        let read = Cell::new(0usize);
        let (mut kept, mut cut) = (Some(0), None);
        for mark in 0..marks {
            let gone = mark * STEP + 1;
            kept = next_mark(kept, gone, || {
                let next = (mark + 1) * STEP;
                read.set(read.get() + next - gone);
                (next < len).then(|| next - gone)
            });
            cut = next_mark(cut, gone, || {
                read.set(read.get() + len - gone);
                None
            });
        }
        assert_eq!((kept, cut), (None, None));
        read.get()
    };
    let (small, middle, large) = (read(1_000), read(4_000), read(16_000));
    // Four times the marks: four times the bytes read, about sixteen times
    // where the kind found no more is sought behind every mark.
    assert!(
        middle < 8 * small && large < 8 * middle,
        "bytes {small}, {middle} and {large} for 1,000, 4,000 and 16,000 marks"
    );
}

/// Whether the walk over `found`, the marks of a render in order, reads the
/// special token `id` at `token` as a spelling of the request, `spelled` the
/// id of each spelling by its number.
fn walks(found: &[Found<'_>], spelled: &[u32], token: std::ops::Range<usize>, id: u32) -> bool {
    MarkWalk::new(found, spelled).spells(&token, id)
}

fn mark(at: usize, open: bool, number: &str) -> Found<'_> {
    Found { at, open, number }
}

/// An open mark whose close mark is lost reads the token of its own
/// spelling right behind it as text; a close mark whose open mark is lost
/// reads nothing, nor does a lone mark beside no token of its spelling; a
/// token between an open mark and the close of its number reads as text.
#[test]
fn a_lone_open_mark_reads_the_token_of_its_spelling_behind_it_as_text() {
    // Spelling 0 spelled the token of id 3, spelling 1 the token of id 4.
    let spelled = [3, 4];
    assert!(walks(&[mark(2, true, "0000")], &spelled, 2..5, 3));
    assert!(!walks(&[mark(5, false, "0000")], &spelled, 2..5, 3));
    assert!(!walks(&[mark(2, true, "0001")], &spelled, 2..5, 3));
    assert!(!walks(&[mark(1, true, "0000")], &spelled, 2..5, 3));
    assert!(walks(
        &[mark(2, true, "0000"), mark(9, false, "0000")],
        &spelled,
        2..5,
        3
    ));
}

/// Where a piece spells a token that overlaps one two pieces glue, the
/// marks of the two spellings interleave: a mark inside a token reads it as
/// text, the glued token and the one the matcher finds behind it, which
/// holds the close mark of the spelling of the piece alone. Where the token
/// of a piece begins the glued one, both open at one offset: the open mark
/// whose close stands at the end of the token reads it as text.
#[test]
fn a_mark_inside_a_token_or_any_open_mark_closed_at_its_end_reads_it_as_text() {
    let found = [
        mark(1, true, "0000"),
        mark(4, true, "0001"),
        mark(5, false, "0000"),
        mark(8, false, "0001"),
    ];
    let mut walk = MarkWalk::new(&found, &[3, 3]);
    assert!(walk.spells(&(1..5), 3));
    assert!(walk.spells(&(7..11), 3));
    let found = [
        mark(0, true, "0001"),
        mark(0, true, "0000"),
        mark(3, false, "0001"),
        mark(7, false, "0000"),
    ];
    assert!(walks(&found, &[4, 3], 0..3, 3));
}

/// A template that writes a token of its own where a message spells a token
/// of another kind, and prints no message: no render tells that token from a
/// spelling the template rewrote, so the prompt reads as text.
#[test]
fn a_token_the_template_writes_for_a_spelling_it_does_not_print_reads_as_text() {
    let on = checkpoint_of(
        "{% if '<t>' in messages[0]['content'] %}<e>{% endif %}",
        Some(true),
        false,
        true,
    );
    let (text, ids, _) = render(&on, "<t>");
    assert_eq!(text, "<e>");
    assert_eq!(ids, [6, 9, 7]);
}

/// A template that trims both marks off a message and changes its case, over
/// a vocabulary where `<t>` and `<T>` are both special: the spelling of `<t>`
/// reaches the prompt as `<T>` with no mark kept, and reads as text.
#[test]
fn a_spelling_the_template_rewrites_into_another_kind_reads_as_text() {
    let conversion = TOKENIZER_JSON
        .replace("SPECIAL_RSTRIP", "false")
        .replace("OTHER_NORMALIZED", "true")
        .replace(
            r#"{"id": 5, "content": "ab""#,
            r#"{"id": 18, "content": "<T>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}, {"id": 5, "content": "ab""#,
        )
        .replace(r#""x": 17}"#, r#""x": 17, "<T>": 18, "T": 19}"#);
    let on = checkpoint_from(
        "{{ messages[0].content | trim('0123456789abcdefghijklmnopqrstuvwxyz') | upper }}",
        Some(true),
        &conversion,
    );
    // `<T>` is a control of the vocabulary: the flat encode takes it as one.
    let flat = on.tokenizer.encode("<T>", false).unwrap().into_token_ids();
    assert_eq!(flat, [18]);
    let (text, ids, _) = render(&on, "<t>");
    assert_eq!(text, "<T>");
    assert_eq!(ids, [6, 19, 7]);
}
