use std::collections::BTreeMap;

use serde::de::{Deserialize, Error as _, IgnoredAny, SeqAccess};

use crate::error;

pub(crate) fn next_field<'de, A, T>(seq: &mut A, name: &'static str) -> Result<T, A::Error>
where
    A: SeqAccess<'de>,
    T: Deserialize<'de>,
{
    seq.next_element::<T>()?
        .ok_or_else(|| A::Error::custom(format!("missing positional field `{name}`")))
}

/// A wrong tag means the payload is a different message type; fail instead of misreading fields.
pub(crate) fn expect_tag<'de, A>(seq: &mut A, expected: &'static str) -> Result<(), A::Error>
where
    A: SeqAccess<'de>,
{
    let tag: String = next_field(seq, "_tag")?;
    if tag != expected {
        return Err(A::Error::custom(format!(
            "wrong msgspec tag: expected `{expected}`, got `{tag}`"
        )));
    }
    Ok(())
}

/// TokenSpeed appends new fields at the end of its structs, so unknown trailing elements are
/// skipped rather than treated as a decode error.
pub(crate) fn drain_trailing<'de, A>(seq: &mut A) -> Result<(), A::Error>
where
    A: SeqAccess<'de>,
{
    while seq.next_element::<IgnoredAny>()?.is_some() {}
    Ok(())
}

pub(crate) fn check_prefix(
    struct_name: &str,
    sent: &[&str],
    declared: &BTreeMap<String, Vec<String>>,
) -> error::Result<()> {
    let Some(engine) = declared.get(struct_name) else {
        return Ok(());
    };
    for (index, field) in sent.iter().enumerate() {
        let message = match engine.get(index) {
            Some(theirs) if theirs == field => continue,
            Some(theirs) => format!(
                "`{struct_name}` field {index} is `{field}` on this side and `{theirs}` on the \
                 engine's (the engine declares {} fields, this side fills {})",
                engine.len(),
                sent.len()
            ),
            None => format!(
                "`{struct_name}` has {} fields on the engine's side, this side fills {} (field \
                 {index}, `{field}`, has no slot there)",
                engine.len(),
                sent.len()
            ),
        };
        return Err(error::Error::WireLayoutMismatch { message });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declared(fields: &[&str]) -> BTreeMap<String, Vec<String>> {
        BTreeMap::from([(
            "S".to_string(),
            fields.iter().map(|field| field.to_string()).collect(),
        )])
    }

    #[test]
    fn a_prefix_the_engine_declares_in_the_same_order_passes() {
        assert!(check_prefix("S", &["a", "b"], &declared(&["a", "b", "c"])).is_ok());
        assert!(
            check_prefix("S", &["a", "b"], &BTreeMap::new()).is_ok(),
            "nothing declared: nothing to compare against"
        );
        assert!(
            check_prefix("T", &["x"], &declared(&["a"])).is_ok(),
            "another struct declared"
        );
    }

    #[test]
    fn a_field_that_moved_or_a_shorter_array_is_named() {
        let moved = check_prefix("S", &["a", "b", "c"], &declared(&["a", "x", "b", "c"]))
            .unwrap_err()
            .to_string();
        assert!(
            moved.contains("`S` field 1 is `b` on this side and `x` on the engine's"),
            "{moved}"
        );
        assert!(
            moved.contains("declares 4 fields, this side fills 3"),
            "{moved}"
        );
        let short = check_prefix("S", &["a", "b", "c"], &declared(&["a", "b"]))
            .unwrap_err()
            .to_string();
        assert!(
            short.contains(
                "`S` has 2 fields on the engine's side, this side fills 3 (field 2, `c`, has no \
                 slot there)"
            ),
            "{short}"
        );
    }
}
