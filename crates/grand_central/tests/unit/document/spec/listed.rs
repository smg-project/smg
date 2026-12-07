//! The read of a document's bindings: a block of the length their list states.

use serde::de::value::SeqDeserializer;
use serde_json::{json, Value};

use super::*;
#[cfg(feature = "operator")]
use crate::document::operator::Format;

/// A document of one profile whose `bindings` key holds `bindings`.
fn bound_by(bindings: Value) -> Value {
    json!({
        "apiVersion": API_VERSION,
        "profiles": { "only": { "filter": ["healthy"], "pick": "passthrough" } },
        "bindings": bindings,
    })
}

/// The bindings of a document that writes `count` bindings of nothing, as
/// the values of a file hand them to the read.
fn of_nothing(count: usize) -> Vec<BindingSpec> {
    let listed = Value::Array(vec![json!({}); count]);
    let spec: PolicySpec = serde_json::from_value(bound_by(listed)).expect("a document reads");
    spec.bindings
}

/// A list that states `stated` bindings and holds `held` bindings of
/// nothing. No value states a length it does not hold: another host's read
/// could.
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

/// The bindings the read makes of `list`.
fn read(list: Stating) -> Vec<BindingSpec> {
    let list = SeqDeserializer::<_, serde_json::Error>::new(list);
    bindings_by_their_length(list).expect("bindings of nothing read")
}

/// A list of values is read into one block of exactly its length: one a
/// binding past the first block, and one of the most bindings a document
/// of the size bound writes.
#[test]
fn a_list_up_to_the_bound_is_read_into_one_block_of_its_length() {
    for count in [BINDINGS_FIRST + 1, BINDINGS_A_DOCUMENT] {
        let bindings = of_nothing(count);
        assert_eq!((bindings.len(), bindings.capacity()), (count, count));
    }
}

/// A list one binding past the bound is read whole: no list is refused
/// for its length, and the room its growth took is given back.
#[test]
fn a_list_past_the_bound_is_read_whole() {
    let count = BINDINGS_A_DOCUMENT + 1;
    let bindings = of_nothing(count);
    assert_eq!((bindings.len(), bindings.capacity()), (count, count));
}

/// A file's bindings reach the read through the reader's typed read of the
/// file's values, which names a refused field by its path. That read hands
/// the list's length on: a file's list one binding past the first block
/// ends in one block of its length, as its values alone do. The reader is
/// the `operator` feature's: the case runs where that feature is built.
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

/// A stated length alone takes the library's first block and no more: a
/// list that states the largest length and holds one binding.
#[test]
fn a_stated_length_alone_takes_no_more_than_the_first_block() {
    let bindings = read(Stating {
        stated: usize::MAX,
        held: 1,
    });
    assert_eq!((bindings.len(), bindings.capacity()), (1, BINDINGS_FIRST));
}

/// A list that fills the first block takes its one reserve, and gives
/// back what it did not fill where it ends short of the length it stated.
#[test]
fn a_list_that_ends_short_of_its_stated_length_gives_the_rest_back() {
    let held = BINDINGS_FIRST + 1;
    let bindings = read(Stating {
        stated: usize::MAX,
        held,
    });
    assert_eq!((bindings.len(), bindings.capacity()), (held, held));
}

/// A list that states no more than the first block holds, and runs past
/// what it stated, grows as any list does.
#[test]
fn a_list_longer_than_it_stated_is_read_whole() {
    let bindings = read(Stating { stated: 2, held: 5 });
    assert_eq!(bindings.len(), 5);
}

/// A `bindings` key that holds no list is refused in the library's words,
/// as it was.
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
