use super::*;

#[test]
fn free_ports_are_each_a_different_one() {
    let ports = HANDED.pick(8).unwrap();
    let different: BTreeSet<u16> = ports.numbers.iter().copied().collect();
    assert_eq!(different.len(), 8);
    assert!(ports.numbers.iter().all(|port| *port != 0));
}

#[test]
fn a_port_handed_to_a_bed_is_handed_to_no_other_until_that_bed_is_gone() {
    // A set of this case's own. No other case takes from it or gives back
    // to it, so it holds what this case's beds were handed and nothing else.
    static OWN: Handed = Handed::new();
    let held = |port: &u16| OWN.0.lock().unwrap().contains(port);

    // The first bed's ports are bound by nothing here, as before its
    // programs bind them: the second bed still gets none of them.
    let first = OWN.pick(8).unwrap();
    let second = OWN.pick(8).unwrap();
    assert!(first
        .numbers
        .iter()
        .all(|port| !second.numbers.contains(port)));
    assert!(first.numbers.iter().all(held));

    // The ports go back with the bed, and the other bed's stay.
    let numbers = first.numbers.clone();
    drop(first);
    assert!(!numbers.iter().any(held));
    assert!(second.numbers.iter().all(held));
}

#[test]
fn ports_picked_later_are_the_beds_own_until_it_is_gone() {
    static OWN: Handed = Handed::new();
    let held = |port: &u16| OWN.0.lock().unwrap().contains(port);

    let mut ports = OWN.pick(2).unwrap();
    let first = ports.numbers().to_vec();
    let more = ports.pick_more(2).unwrap();
    assert_eq!(ports.numbers(), [first.clone(), more.clone()].concat());
    assert!(more.iter().all(|port| !first.contains(port)) && more[0] != more[1]);
    assert!(more.iter().all(held));
    drop(ports);
    assert!(!first.iter().chain(&more).any(held));
}

#[test]
fn preset_ports_are_handed_in_order_across_pick_and_pick_more() {
    let source = preset([10, 20, 30, 40]);
    let mut ports = source.pick(2).unwrap();
    assert_eq!(ports.numbers(), [10, 20]);
    assert!(ports.pick_more(3).is_err());
    assert_eq!(ports.numbers(), [10, 20]);
    assert_eq!(ports.pick_more(2).unwrap(), [30, 40]);
    assert_eq!(ports.numbers(), [10, 20, 30, 40]);
    assert!(ports.pick_more(1).is_err());
    // Preset ports are spent: dropping them gives none back to the queue.
    drop(ports);
    assert!(source.pick(1).is_err());
}
