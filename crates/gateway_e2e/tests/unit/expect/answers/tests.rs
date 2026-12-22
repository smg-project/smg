use super::*;

#[test]
fn a_header_rule_holds_of_a_value_or_of_none() {
    let rule = |text: &str| -> HeaderRule { serde_yaml::from_str(text).unwrap() };
    let seven = "7".to_string();
    let word = "soon".to_string();
    for (text, of_seven, of_word, of_none) in [
        ("\"7\"", true, false, false),
        ("{ present: true }", true, true, false),
        ("{ present: false }", false, false, true),
        ("{ min: 7 }", true, false, false),
        ("{ max: 6.5 }", false, false, false),
        ("{ present: true, min: 1, max: 15 }", true, false, false),
    ] {
        let rule = rule(text);
        assert_eq!(
            header_holds(&rule, Some(&seven), Duration::ZERO, None),
            of_seven,
            "{text} of 7"
        );
        assert_eq!(
            header_holds(&rule, Some(&word), Duration::ZERO, None),
            of_word,
            "{text} of a word"
        );
        assert_eq!(
            header_holds(&rule, None, Duration::ZERO, None),
            of_none,
            "{text} of no header"
        );
    }
}

#[test]
fn less_seconds_since_lowers_min_by_whole_seconds_rounded_up() {
    let rule: HeaderRule =
        serde_yaml::from_str("{ min: 30, max: 30, less_seconds_since: start }").unwrap();
    let mark = Duration::from_millis(1000);
    assert!(header_holds(
        &rule,
        Some(&"30".to_string()),
        Duration::from_millis(1000),
        Some(mark)
    ));
    assert!(!header_holds(
        &rule,
        Some(&"29".to_string()),
        Duration::from_millis(1000),
        Some(mark)
    ));
    assert!(header_holds(
        &rule,
        Some(&"29".to_string()),
        Duration::from_millis(1001),
        Some(mark)
    ));
    assert!(!header_holds(
        &rule,
        Some(&"28".to_string()),
        Duration::from_millis(1001),
        Some(mark)
    ));
    assert!(header_holds(
        &rule,
        Some(&"23".to_string()),
        Duration::from_millis(7200),
        Some(mark)
    ));
    assert!(!header_holds(
        &rule,
        Some(&"22".to_string()),
        Duration::from_millis(7200),
        Some(mark)
    ));
    assert!(!header_holds(
        &rule,
        Some(&"31".to_string()),
        Duration::from_millis(7200),
        Some(mark)
    ));
    let short: HeaderRule =
        serde_yaml::from_str("{ min: 5, max: 5, less_seconds_since: start }").unwrap();
    assert!(header_holds(
        &short,
        Some(&"0".to_string()),
        Duration::from_millis(5100),
        Some(mark)
    ));
    assert!(!header_holds(
        &short,
        Some(&"0".to_string()),
        Duration::from_millis(5000),
        Some(mark)
    ));
}

fn first_out_of_turn(workers: &[Option<&str>]) -> Option<usize> {
    let mut named: Vec<&str> = workers.iter().flatten().copied().collect();
    named.sort_unstable();
    named.dedup();
    let n = named.len();
    for at in 0..workers.len() {
        let Some(worker) = workers[at] else {
            return Some(at + 1);
        };
        let ok = if at < n {
            !workers[..at].contains(&Some(worker))
        } else {
            workers[at - n] == Some(worker)
        };
        if !ok {
            return Some(at + 1);
        }
    }
    None
}

#[test]
fn out_of_turn_follows_its_definition_for_every_short_sequence() {
    let alphabets: [(&[Option<&str>], u32); 2] = [
        (&[Some("a"), Some("b"), None], 6),
        (&[Some("a"), Some("b"), Some("c")], 5),
    ];
    for (letters, longest) in alphabets {
        for length in 0..=longest {
            for mut number in 0..letters.len().pow(length) {
                let mut workers = Vec::new();
                for _ in 0..length {
                    workers.push(letters[number % letters.len()]);
                    number /= letters.len();
                }
                assert_eq!(
                    out_of_turn(&workers),
                    first_out_of_turn(&workers),
                    "{workers:?}"
                );
            }
        }
    }
}
