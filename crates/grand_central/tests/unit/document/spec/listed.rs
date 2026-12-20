use serde::de::value::SeqDeserializer;
use serde_json::{json, Value};

use super::*;
#[cfg(feature = "operator")]
use crate::document::operator::Format;

fn bound_by(bindings: Value) -> Value {
    json!({
        "apiVersion": API_VERSION,
        "profiles": { "only": { "filter": ["healthy"], "pick": "passthrough" } },
        "bindings": bindings,
    })
}

fn of_nothing(count: usize) -> Vec<BindingSpec> {
    let listed = Value::Array(vec![json!({}); count]);
    let spec: PolicySpec = serde_json::from_value(bound_by(listed)).expect("a document reads");
    spec.bindings
}

struct Stating {
    stated: usize,
    held: usize,
}

impl Iterator for Stating {
    type Item = Value;

    fn next(&mut self) -> Option<Value> {
        self.held = self.held.checked_sub(1)?;
        Some(json!({}))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.stated, Some(self.stated))
    }
}

fn read(list: Stating) -> Vec<BindingSpec> {
    let list = SeqDeserializer::<_, serde_json::Error>::new(list);
    bindings_by_their_length(list).expect("bindings of nothing read")
}

#[test]
fn a_list_up_to_the_bound_is_read_into_one_block_of_its_length() {
    for count in [BINDINGS_FIRST + 1, BINDINGS_A_DOCUMENT] {
        let bindings = of_nothing(count);
        assert_eq!((bindings.len(), bindings.capacity()), (count, count));
    }
}

#[test]
fn a_list_past_the_bound_is_read_whole() {
    let count = BINDINGS_A_DOCUMENT + 1;
    let bindings = of_nothing(count);
    assert_eq!((bindings.len(), bindings.capacity()), (count, count));
}

#[cfg(feature = "operator")]
#[test]
fn a_files_list_ends_in_one_block_of_its_length() {
    let count = BINDINGS_FIRST + 1;
    let file = format!(
        "apiVersion: {API_VERSION}\n\
         profiles:\n  only:\n    filter: [healthy]\n    pick: passthrough\n\
         bindings:\n{}",
        "- {}\n".repeat(count)
    );
    let spec = Format::Yaml
        .read(file.as_bytes())
        .expect("a file of bindings of nothing reads");
    assert_eq!(
        (spec.bindings.len(), spec.bindings.capacity()),
        (count, count)
    );
}

#[test]
fn a_stated_length_alone_takes_no_more_than_the_first_block() {
    let bindings = read(Stating {
        stated: usize::MAX,
        held: 1,
    });
    assert_eq!((bindings.len(), bindings.capacity()), (1, BINDINGS_FIRST));
}

#[test]
fn a_list_that_ends_short_of_its_stated_length_gives_the_rest_back() {
    let held = BINDINGS_FIRST + 1;
    let bindings = read(Stating {
        stated: usize::MAX,
        held,
    });
    assert_eq!((bindings.len(), bindings.capacity()), (held, held));
}

#[test]
fn a_list_longer_than_it_stated_is_read_whole() {
    let bindings = read(Stating { stated: 2, held: 5 });
    assert_eq!(bindings.len(), 5);
}

#[test]
fn a_bindings_key_that_holds_no_list_keeps_its_refusal() {
    let refused = serde_json::from_value::<PolicySpec>(bound_by(json!(3))).expect_err("no list");
    assert!(
        refused
            .to_string()
            .contains("invalid type: integer `3`, expected a sequence"),
        "{refused}"
    );
}
