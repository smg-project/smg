use std::{fmt, sync::Arc};

#[cfg(feature = "runtime")]
use serde::de::IgnoredAny;
use serde::{
    de::{DeserializeSeed, Error, MapAccess, SeqAccess, Visitor},
    Deserializer,
};

use crate::worker::NamedValue;
#[cfg(feature = "runtime")]
use crate::worker::SchedulerLoadSnapshot;

/// Ranks of a worker a report considers: those below it, and the one rank of its engine the worker
/// is registered for. A record or row of any other rank is dropped unread.
#[cfg(feature = "runtime")]
pub(crate) const MAX_RANKS: usize = 64;
#[cfg(feature = "runtime")]
const MAX_LOAD_ROWS: usize = MAX_RANKS * 16;
pub(crate) const MAX_VALUES: usize = 64;
const MAX_NAME_BYTES: usize = 63;
const MAX_UNIT_BYTES: usize = 31;

#[cfg(feature = "runtime")]
pub(crate) fn considers(pinned: Option<usize>, dp_rank: i32) -> bool {
    usize::try_from(dp_rank).is_ok_and(|rank| rank < MAX_RANKS || pinned == Some(rank))
}

/// Returns how many rows left for their rank; with `one_engine`, a repeat of a kept rank, or of
/// one of the first [`MAX_RANKS`] ranks that left, also leaves, uncounted. Kept rows keep their
/// order.
#[cfg(feature = "runtime")]
pub(crate) fn bound_ranks(
    loads: &mut Vec<SchedulerLoadSnapshot>,
    pinned: Option<usize>,
    one_engine: bool,
) -> usize {
    let mut left = 0;
    let mut gone = [0_i32; MAX_RANKS];
    let mut below = [false; MAX_RANKS];
    let mut past = false;
    loads.retain(|row| {
        if !considers(pinned, row.dp_rank) {
            let again = one_engine && gone[..left.min(MAX_RANKS)].contains(&row.dp_rank);
            if !again {
                if let Some(rank) = gone.get_mut(left) {
                    *rank = row.dp_rank;
                }
                left += 1;
            }
            return false;
        }
        let seen = match usize::try_from(row.dp_rank) {
            Ok(rank) if rank < MAX_RANKS => &mut below[rank],
            _ => &mut past,
        };
        !(std::mem::replace(seen, true) && one_engine)
    });
    loads.shrink_to(MAX_RANKS);
    left
}

/// One row gets room for that row alone (the worker keeps the report until its next poll);
/// sequences past [`MAX_LOAD_ROWS`] fail rather than allocate unbounded rows.
#[cfg(feature = "runtime")]
pub(crate) fn rows<'de, D>(source: D) -> Result<Vec<SchedulerLoadSnapshot>, D::Error>
where
    D: Deserializer<'de>,
{
    struct Rows;

    impl<'de> Visitor<'de> for Rows {
        type Value = Vec<SchedulerLoadSnapshot>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a sequence")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let hint = seq.size_hint();
            // A match in place of `?`, as the plain list read has it: `?` moves each row once more.
            let first = match seq.next_element() {
                Ok(Some(row)) => row,
                Ok(None) => return Ok(Vec::new()),
                Err(error) => return Err(error),
            };
            let second = match seq.next_element() {
                Ok(Some(row)) => row,
                Ok(None) => return Ok(vec![first]),
                Err(error) => return Err(error),
            };
            let mut rows = match hint {
                Some(size) => Vec::with_capacity(size.clamp(2, MAX_LOAD_ROWS)),
                None => Vec::new(),
            };
            rows.push(first);
            rows.push(second);
            loop {
                if rows.len() == MAX_LOAD_ROWS {
                    return match seq.next_element::<IgnoredAny>() {
                        Ok(Some(_)) => Err(Error::custom(format_args!(
                            "too many load rows (max {MAX_LOAD_ROWS})"
                        ))),
                        Ok(None) => Ok(rows),
                        Err(error) => Err(error),
                    };
                }
                match seq.next_element() {
                    Ok(Some(row)) => rows.push(row),
                    Ok(None) => return Ok(rows),
                    Err(error) => return Err(error),
                }
            }
        }
    }

    source.deserialize_seq(Rows)
}

/// The first of a name stands, and a dropped entry keeps no name from a later one.
pub(crate) fn stands(name: &str, unit: &str, value: f64, kept: &[NamedValue]) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_BYTES
        && unit.len() <= MAX_UNIT_BYTES
        && value.is_finite()
        && !kept.iter().any(|kept| *kept.name == *name)
}

/// Returns how many entries left; capacity beyond [`MAX_VALUES`] is given back, so a report holds
/// the bound's room at most, as a pushed record's list.
pub(crate) fn bound(values: &mut Vec<NamedValue>) -> usize {
    if values.is_empty() {
        values.shrink_to(MAX_VALUES);
        return 0;
    }
    let stated = values.len();
    values.truncate(MAX_VALUES);
    let mut kept = 0;
    for at in 0..values.len() {
        let entry = &values[at];
        if stands(&entry.name, &entry.unit, entry.value, &values[..kept]) {
            if kept != at {
                values.swap(kept, at);
            }
            kept += 1;
        }
    }
    values.truncate(kept);
    values.shrink_to(MAX_VALUES);
    stated - kept
}

/// Fails no answer over a well-formed key; a key of any other shape reads as no list. A token no
/// JSON reader takes, a bare `NaN` among them, still fails the whole body.
pub(crate) fn stated<'de, D>(source: D) -> Result<Vec<NamedValue>, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(match source.deserialize_any(Read::Values)? {
        Stated::List(values) => values,
        _ => Vec::new(),
    })
}

enum Stated {
    Text(Arc<str>),
    Unsigned(u64),
    /// A whole number stated as present: an age alone takes it.
    Present(u64),
    Signed(i64),
    Float(f64),
    Null,
    List(Vec<NamedValue>),
    Named(NamedValue),
    Key(Key),
    Other,
}

/// A value left is still read as a value, so a token that fails a body fails it here too; only a
/// name and a unit are made strings.
#[derive(Clone, Copy)]
enum Read {
    Values,
    Entry,
    Key,
    Text,
    Rest,
}

#[derive(Clone, Copy)]
enum Key {
    Name,
    Unit,
    Value,
    AgeMs,
    Other,
}

impl Key {
    fn at(place: u64) -> Self {
        match place {
            0 => Self::Name,
            1 => Self::Unit,
            2 => Self::Value,
            3 => Self::AgeMs,
            _ => Self::Other,
        }
    }
}

/// A field stated twice, or as something its type does not read, breaks the entry: it is still read
/// to its end, and stands as one with no name.
#[derive(Default)]
struct Fields {
    name: Option<Arc<str>>,
    unit: Option<Arc<str>>,
    value: Option<f64>,
    age_ms: Option<Option<u32>>,
    broken: bool,
}

impl Fields {
    fn place(&self, key: Key) -> Read {
        match key {
            Key::Name if !self.broken && self.name.is_none() => Read::Text,
            Key::Unit if !self.broken && self.unit.is_none() => Read::Text,
            _ => Read::Rest,
        }
    }

    fn take(&mut self, key: Key, stated: Stated) {
        let fresh = match (key, stated) {
            (Key::Name, Stated::Text(name)) => self.name.replace(name).is_none(),
            (Key::Unit, Stated::Text(unit)) => self.unit.replace(unit).is_none(),
            (Key::Value, Stated::Unsigned(value)) => self.value.replace(value as f64).is_none(),
            (Key::Value, Stated::Signed(value)) => self.value.replace(value as f64).is_none(),
            (Key::Value, Stated::Float(value)) => self.value.replace(value).is_none(),
            (Key::AgeMs, Stated::Null) => self.age_ms.replace(None).is_none(),
            (Key::AgeMs, Stated::Unsigned(age) | Stated::Present(age)) => {
                u32::try_from(age).is_ok_and(|age| self.age_ms.replace(Some(age)).is_none())
            }
            (Key::Other, _) => true,
            _ => false,
        };
        self.broken |= !fresh;
    }

    fn named(self) -> Stated {
        match self {
            Self {
                name: Some(name),
                unit: Some(unit),
                value: Some(value),
                age_ms,
                broken: false,
            } => Stated::Named(NamedValue {
                name,
                unit,
                value,
                age_ms: age_ms.flatten(),
            }),
            _ => Stated::Other,
        }
    }
}

impl<'de> DeserializeSeed<'de> for Read {
    type Value = Stated;

    fn deserialize<D: Deserializer<'de>>(self, source: D) -> Result<Stated, D::Error> {
        source.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for Read {
    type Value = Stated;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("any value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<Stated, E> {
        Ok(Stated::Other)
    }

    fn visit_i64<E>(self, value: i64) -> Result<Stated, E> {
        Ok(match (self, u64::try_from(value)) {
            // A key reads by place as an unsigned number alone.
            (Self::Key, _) | (_, Err(_)) => Stated::Signed(value),
            (_, Ok(value)) => Stated::Unsigned(value),
        })
    }

    fn visit_u64<E>(self, value: u64) -> Result<Stated, E> {
        Ok(Stated::Unsigned(value))
    }

    fn visit_f64<E>(self, value: f64) -> Result<Stated, E> {
        Ok(Stated::Float(value))
    }

    fn visit_str<E>(self, text: &str) -> Result<Stated, E> {
        Ok(match self {
            Self::Key => Stated::Key(match text {
                "name" => Key::Name,
                "unit" => Key::Unit,
                "value" => Key::Value,
                "age_ms" => Key::AgeMs,
                _ => Key::Other,
            }),
            Self::Text => Stated::Text(Arc::from(text)),
            Self::Values | Self::Entry | Self::Rest => Stated::Other,
        })
    }

    fn visit_unit<E>(self) -> Result<Stated, E> {
        Ok(Stated::Null)
    }

    // The rest is what a non-JSON source may state; each reads as the buffered read gave it to the
    // derived readers, so none fails an answer.
    fn visit_u16<E: Error>(self, value: u16) -> Result<Stated, E> {
        self.visit_u32(value.into())
    }

    fn visit_u32<E>(self, value: u32) -> Result<Stated, E> {
        Ok(match self {
            Self::Key => Stated::Other,
            _ => Stated::Unsigned(value.into()),
        })
    }

    fn visit_char<E>(self, _: char) -> Result<Stated, E> {
        Ok(Stated::Other)
    }

    fn visit_bytes<E: Error>(self, bytes: &[u8]) -> Result<Stated, E> {
        match (str::from_utf8(bytes), self) {
            (Ok(text), _) => self.visit_str(text),
            (Err(_), Self::Key) => Ok(Stated::Key(Key::Other)),
            (Err(_), _) => Ok(Stated::Other),
        }
    }

    fn visit_none<E>(self) -> Result<Stated, E> {
        Ok(Stated::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, source: D) -> Result<Stated, D::Error> {
        Ok(match source.deserialize_any(Self::Rest)? {
            Stated::Unsigned(age) => Stated::Present(age),
            _ => Stated::Other,
        })
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, source: D) -> Result<Stated, D::Error> {
        source.deserialize_any(Self::Rest).map(|_| Stated::Other)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut list: A) -> Result<Stated, A::Error> {
        match self {
            Self::Values => {
                let room = list.size_hint().map_or(0, |stated| stated.min(MAX_VALUES));
                let mut values = Vec::with_capacity(room);
                while let Some(entry) = list.next_element_seed(Self::Entry)? {
                    values.push(match entry {
                        Stated::Named(value) => value,
                        _ => NamedValue {
                            name: Arc::default(),
                            unit: Arc::default(),
                            value: 0.0,
                            age_ms: None,
                        },
                    });
                }
                Ok(Stated::List(values))
            }
            Self::Entry => {
                let mut fields = Fields::default();
                let mut place = 0;
                while let Some(stated) = list.next_element_seed(fields.place(Key::at(place)))? {
                    fields.take(Key::at(place), stated);
                    place += 1;
                }
                fields.broken |= place != 4;
                Ok(fields.named())
            }
            Self::Key | Self::Text | Self::Rest => {
                while list.next_element_seed(Self::Rest)?.is_some() {}
                Ok(Stated::Other)
            }
        }
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entry: A) -> Result<Stated, A::Error> {
        let Self::Entry = self else {
            while entry.next_key_seed(Self::Rest)?.is_some() {
                entry.next_value_seed(Self::Rest)?;
            }
            return Ok(Stated::Other);
        };
        let mut fields = Fields::default();
        while let Some(key) = entry.next_key_seed(Self::Key)? {
            let key = match key {
                Stated::Key(key) => key,
                Stated::Unsigned(place) => Key::at(place),
                _ => {
                    fields.broken = true;
                    Key::Other
                }
            };
            fields.take(key, entry.next_value_seed(fields.place(key))?);
        }
        Ok(fields.named())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::SchedulerLoadSnapshot;

    fn value(name: &str, unit: &str, value: f64) -> NamedValue {
        NamedValue {
            name: name.into(),
            unit: unit.into(),
            value,
            age_ms: None,
        }
    }

    fn names(values: &[NamedValue]) -> Vec<&str> {
        values.iter().map(|value| value.name.as_ref()).collect()
    }

    #[test]
    fn a_list_keeps_its_first_entries_and_a_dropped_ones_place_goes_to_none() {
        let mut values: Vec<_> = (0..=64)
            .map(|index| value(&format!("ready_{index}"), "items", f64::from(index)))
            .collect();
        let mut whole = values.clone();
        assert_eq!(bound(&mut whole), 1);
        assert_eq!(whole.len(), 64);
        assert_eq!(whole.last().map(|last| last.value), Some(63.0));
        values[0].value = f64::NAN;
        assert_eq!(bound(&mut values), 2);
        assert_eq!(values.len(), 63);
        assert_eq!(names(&values)[0], "ready_1");
    }

    #[test]
    fn a_list_stated_past_the_bounds_gives_the_room_of_what_left_back() {
        let entries = |count: u32| -> Vec<_> {
            (0..count)
                .map(|index| value(&format!("ready_{index}"), "items", f64::from(index)))
                .collect()
        };
        let mut past = entries(4_096);
        assert_eq!(bound(&mut past), 4_096 - MAX_VALUES);
        assert_eq!(past.len(), MAX_VALUES);
        assert_eq!(past.capacity(), MAX_VALUES);
        let mut one = entries(4_096);
        for entry in &mut one[1..] {
            entry.value = f64::NAN;
        }
        assert_eq!(bound(&mut one), 4_095);
        assert_eq!((one.len(), one.capacity()), (1, MAX_VALUES));
        let mut within = entries(MAX_VALUES as u32);
        let lies = (within.as_ptr(), within.capacity());
        assert_eq!(bound(&mut within), 0);
        assert_eq!((within.as_ptr(), within.capacity()), lies);
    }

    #[test]
    fn a_list_drops_each_entry_past_a_bound_and_keeps_the_rest_as_stated() {
        let name = "é".repeat(31) + "e";
        let unit = "ø".repeat(15) + "o";
        let mut values = vec![
            value("", "items", 1.0),
            value(&"é".repeat(32), "items", 2.0),
            value("ready", &"ø".repeat(16), 3.0),
            value(&name, &unit, 4.0),
            value("depth", "items", f64::NEG_INFINITY),
            value("depth", "items", 5.0),
            value("depth", "items", 6.0),
            value("rate", "items/s", 7.0),
        ];
        let kept = [values[3].clone(), values[5].clone(), values[7].clone()];
        assert_eq!(bound(&mut values), 5);
        assert_eq!(values, kept);
        assert!(values.iter().zip(&kept).all(|(left, stated)| {
            Arc::ptr_eq(&left.name, &stated.name) && Arc::ptr_eq(&left.unit, &stated.unit)
        }));
        assert_eq!(bound(&mut values), 0);
        assert_eq!(values, kept);
        assert_eq!(bound(&mut Vec::new()), 0);
    }

    #[test]
    fn a_well_formed_values_key_fails_no_answer_whatever_it_states() {
        let read = |values: &str| -> SchedulerLoadSnapshot {
            let answer = format!(
                r#"{{"dp_rank":2,"num_running_reqs":5,"values":{values},"num_waiting_reqs":7}}"#
            );
            serde_json::from_str(&answer).expect("the answer is read")
        };
        for other in [r#"{"depth":3}"#, r#""deep""#, "3", "null", "true"] {
            let snapshot = read(other);
            assert!(snapshot.values.is_empty(), "{other}");
            assert_eq!(
                (
                    snapshot.dp_rank,
                    snapshot.num_running_reqs,
                    snapshot.num_waiting_reqs
                ),
                (2, 5, 7),
                "{other}"
            );
        }
        let mut snapshot = read(
            r#"[{"name":"depth","unit":"items","value":3,"age_ms":41},
                7,
                {"name":"rate","unit":"items/s","value":"fast"},
                {"name":"lag","value":2.5},
                {"name":"wait","unit":"ms","value":1.5,"age_ms":-1},
                {"name":"rate","unit":"items/s","value":0.5,"more":[1]}]"#,
        );
        assert_eq!(names(&snapshot.values), ["depth", "", "", "", "", "rate"]);
        assert_eq!(snapshot.values[0].age_ms, Some(41));
        assert_eq!(snapshot.num_waiting_reqs, 7);
        assert_eq!(snapshot.bound_values(), 4);
        assert_eq!(names(&snapshot.values), ["depth", "rate"]);
        assert_eq!(snapshot.values[1].value, 0.5);
        let snapshot = read(
            r#"[["place","items",-4,null],
                ["short","items",4],
                ["long","items",4,null,5],
                {"name":"twice","unit":"items","value":1,"value":2},
                {"name":"deep","unit":{"of":["items"]},"value":1},
                {"name":"last","unit":"items","value":1}]"#,
        );
        assert_eq!(names(&snapshot.values), ["place", "", "", "", "", "last"]);
        assert_eq!(snapshot.values[0].value, -4.0);
        assert_eq!(snapshot.num_waiting_reqs, 7);
        for refused in [
            r#"[{"name":"depth","unit":"items","value":3,"more":1e400}]"#,
            r#"[{"name":"depth","unit":"items","value":3,"more":"\udc00"}]"#,
            r#"[{"name":"depth","unit":[1e400],"value":3}]"#,
            r#"{"depth":1e400}"#,
        ] {
            let answer = format!(r#"{{"dp_rank":2,"values":{refused}}}"#);
            assert!(
                serde_json::from_str::<SchedulerLoadSnapshot>(&answer).is_err(),
                "{refused}"
            );
        }
    }

    #[cfg(feature = "runtime")]
    #[test]
    fn one_engines_rank_past_the_bound_leaves_once_however_often_it_is_stated() {
        let mut engine: Vec<_> = [0, 70, 1, 70]
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                ..Default::default()
            })
            .into();
        // A rollup lists a row a worker: each of its rows still counts.
        let mut rollup = engine.clone();
        assert_eq!(
            (
                bound_ranks(&mut engine, None, true),
                bound_ranks(&mut rollup, None, false)
            ),
            (1, 2)
        );
        for kept in [&engine, &rollup] {
            assert!(kept.iter().map(|row| row.dp_rank).eq([0, 1]));
        }
        // The first 64 ranks that leave are remembered: a repeat of the first or 64th leaves
        // uncounted, and each row of a 65th counts.
        let mut long: Vec<_> = (64..128)
            .chain([64, 127, 128, 128])
            .map(|dp_rank| SchedulerLoadSnapshot {
                dp_rank,
                ..Default::default()
            })
            .collect();
        assert_eq!(bound_ranks(&mut long, None, true), 66);
    }

    #[test]
    fn bound_handles_empty_and_single_element_lists() {
        let mut empty = Vec::new();
        assert_eq!(bound(&mut empty), 0);
        assert_eq!((empty.len(), empty.capacity()), (0, 0));

        let mut roomy = Vec::with_capacity(MAX_VALUES * 4);
        assert_eq!(bound(&mut roomy), 0);
        assert!(roomy.is_empty());
        assert!(roomy.capacity() <= MAX_VALUES);

        let mut valid_one = vec![value("depth", "items", 3.0)];
        let ptr = valid_one.as_ptr();
        let name = Arc::clone(&valid_one[0].name);
        assert_eq!(bound(&mut valid_one), 0);
        assert_eq!(valid_one.len(), 1);
        assert_eq!(valid_one.as_ptr(), ptr);
        assert!(Arc::ptr_eq(&valid_one[0].name, &name));

        for bad in [
            value("", "items", 1.0),
            value("depth", "items", f64::NAN),
            value(&"a".repeat(MAX_NAME_BYTES + 1), "items", 1.0),
            value("depth", &"u".repeat(MAX_UNIT_BYTES + 1), 1.0),
        ] {
            let mut single = vec![bad];
            assert_eq!(bound(&mut single), 1);
            assert!(single.is_empty());
        }
    }

    #[cfg(feature = "runtime")]
    #[test]
    fn rows_rejects_arrays_past_the_row_cap_and_keeps_exact_parity_within_it() {
        use serde::de::value::{Error as ValueError, MapDeserializer};

        #[derive(serde::Deserialize)]
        struct Envelope {
            #[serde(deserialize_with = "rows")]
            loads: Vec<SchedulerLoadSnapshot>,
        }

        let parse = |json: &str| serde_json::from_str::<Envelope>(json).map(|e| e.loads);
        let empty_rows_json = |count: usize| {
            let mut s = String::with_capacity(16 + count * 3);
            s.push_str(r#"{"loads":["#);
            for i in 0..count {
                if i > 0 {
                    s.push(',');
                }
                s.push_str("{}");
            }
            s.push_str("]}");
            s
        };
        let ranked_json = |ranks: std::ops::Range<i32>| {
            let items: Vec<_> = ranks.map(|r| format!(r#"{{"dp_rank":{r}}}"#)).collect();
            format!(r#"{{"loads":[{}]}}"#, items.join(","))
        };

        // Crafted 10,000-row payload must be rejected instead of allocating 10,000 rows.
        assert_eq!(MAX_LOAD_ROWS, 1024);
        assert!(parse(&empty_rows_json(10_000)).is_err());
        // Exact boundary: MAX_LOAD_ROWS rows accepted, MAX_LOAD_ROWS + 1 rejected.
        assert_eq!(
            parse(&empty_rows_json(MAX_LOAD_ROWS)).unwrap().len(),
            MAX_LOAD_ROWS
        );
        assert!(parse(&empty_rows_json(MAX_LOAD_ROWS + 1)).is_err());
        // Syntax error right after the MAX_LOAD_ROWS-th row must still fail.
        let mut bad_tail = empty_rows_json(MAX_LOAD_ROWS);
        bad_tail.truncate(bad_tail.len() - 2);
        bad_tail.push_str(",NaN]}");
        assert!(parse(&bad_tail).is_err());

        // Exact parity and capacity across 0, 1, 2, 64, 65, and 128 ranked rows.
        let r0 = parse(r#"{"loads":[]}"#).unwrap();
        assert_eq!((r0.len(), r0.capacity()), (0, 0));

        let r1 = parse(&ranked_json(0..1)).unwrap();
        assert_eq!((r1.len(), r1.capacity()), (1, 1));

        let r2 = parse(&ranked_json(0..2)).unwrap();
        let mut grown = Vec::new();
        for row in &r2 {
            grown.push(row.clone());
        }
        assert_eq!((r2.len(), r2.capacity()), (2, grown.capacity()));

        let mut r64 = parse(&ranked_json(0..64)).unwrap();
        assert_eq!(r64.len(), 64);
        assert_eq!(bound_ranks(&mut r64, None, true), 0);
        assert_eq!(r64.len(), 64);

        let r65 = parse(&ranked_json(0..65)).unwrap();
        assert_eq!(r65.len(), 65);
        let mut unpinned = r65.clone();
        assert_eq!(bound_ranks(&mut unpinned, None, true), 1);
        assert_eq!(unpinned.len(), 64);
        let mut pinned64 = r65;
        assert_eq!(bound_ranks(&mut pinned64, Some(64), true), 0);
        assert_eq!(pinned64.len(), 65);
        assert_eq!(pinned64.last().unwrap().dp_rank, 64);

        // High rank >= 64 in a 128-rank engine survives for a pinned worker.
        let mut r128 = parse(&ranked_json(0..128)).unwrap();
        assert_eq!(bound_ranks(&mut r128, Some(127), true), 63);
        assert_eq!(r128.len(), 65);
        assert_eq!(r128.last().unwrap().dp_rank, 127);

        // Rollup with > MAX_RANKS downstream workers (dp_rank: 0) keeps all rows.
        let rollup_items: Vec<_> = (0..70)
            .map(|i| format!(r#"{{"worker":"http://w{i}:8000","dp_rank":0}}"#))
            .collect();
        let mut rollup = parse(&format!(r#"{{"loads":[{}]}}"#, rollup_items.join(","))).unwrap();
        assert_eq!(bound_ranks(&mut rollup, None, false), 0);
        assert_eq!(rollup.len(), 70);

        // Malformed elements and non-sequence payloads fail cleanly.
        for bad in [
            r#"{"loads":123}"#,
            r#"{"loads":[{"dp_rank":"bad"}]}"#,
            r#"{"loads":[{},{"dp_rank":"bad"}]}"#,
            r#"{"loads":[{},{},{"dp_rank":"bad"}]}"#,
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }

        // Known size_hint pre-sizes cleanly without reallocs and clamps hostile hints.
        let hinted_val: serde_json::Value = serde_json::from_str(&ranked_json(0..10)).unwrap();
        let hinted: Envelope = serde_json::from_value(hinted_val).unwrap();
        assert_eq!((hinted.loads.len(), hinted.loads.capacity()), (10, 10));

        struct HintedSeq {
            left: usize,
            hint: Option<usize>,
        }
        impl<'de> SeqAccess<'de> for HintedSeq {
            type Error = ValueError;
            fn next_element_seed<T: DeserializeSeed<'de>>(
                &mut self,
                seed: T,
            ) -> Result<Option<T::Value>, Self::Error> {
                if self.left == 0 {
                    return Ok(None);
                }
                self.left -= 1;
                let map = MapDeserializer::<_, ValueError>::new(std::iter::empty::<(&str, i32)>());
                seed.deserialize(map).map(Some)
            }
            fn size_hint(&self) -> Option<usize> {
                self.hint
            }
        }
        struct HintedDe {
            left: usize,
            hint: Option<usize>,
        }
        impl<'de> Deserializer<'de> for HintedDe {
            type Error = ValueError;
            fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
                visitor.visit_seq(HintedSeq {
                    left: self.left,
                    hint: self.hint,
                })
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
                option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum
                identifier ignored_any
            }
        }

        let hostile = rows(HintedDe {
            left: 3,
            hint: Some(usize::MAX),
        })
        .unwrap();
        assert_eq!((hostile.len(), hostile.capacity()), (3, 1024));

        let under = rows(HintedDe {
            left: 3,
            hint: Some(0),
        })
        .unwrap();
        assert_eq!(under.len(), 3);
    }
}
