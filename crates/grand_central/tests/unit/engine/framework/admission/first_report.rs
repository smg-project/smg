//! A worker that a list's first ask enters reads its first report off the
//! snapshot told last, where the snapshot of the ask holds none of it.

use super::*;

#[test]
fn a_list_asked_behind_a_telling_reads_the_first_report_its_snapshot_lacks() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    let told = room.loads(&[(0, 3)], start);
    room.admitted.reported(&told, &room.clock, start);
    room.staffed(&room.loads(&[], start), start);
    assert_eq!(room.first(), (3.0, 4.0, 1));
}

#[test]
fn a_report_in_the_snapshot_of_the_ask_is_read_ahead_of_the_one_told() {
    let room = room(vec![load_limit(&[(QUEUED, 1.0)], 4.0, None)], 1);
    let start = Instant::now();
    let told = room.loads(&[(0, 3)], start);
    room.admitted.reported(&told, &room.clock, start);
    room.staffed(&room.loads(&[(0, 1)], start), start);
    assert_eq!(room.first(), (1.0, 4.0, 1));
}
