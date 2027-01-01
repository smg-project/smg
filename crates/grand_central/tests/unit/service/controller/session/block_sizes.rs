//! Block-size wire cases: `Welcome.hashing` and `HashingPush` on moved sweeps.

use super::{counts::reading, *};
use crate::worker_host::{tests::block_size_of_record, KvTables};

/// Leading bed in its first grace period, where frames state gateway count 0 and no pass tells it.
async fn leading() -> (Bed, Arc<KvTables>) {
    let mut bed = bed_with(PATIENT, Some((LONG_GRACE, PRESENT_MAX)), None).await;
    bed.leads(1);
    let tables = bed.shared.objects.kv_tables();
    (bed, tables.expect("the bed's objects keep KV tables"))
}

fn listed(models: &[(&str, u32)]) -> Vec<proto::ModelHashing> {
    let entry = |&(model, block_size): &(&str, u32)| proto::ModelHashing {
        model: model.to_owned(),
        block_size,
        kind: proto::HashKind::Token.into(),
        seed_rule: String::new(),
    };
    models.iter().map(entry).collect()
}

pub(super) fn sizes_told(seq: u64, models: &[(&str, u32)]) -> proto::ControllerFrame {
    let models = listed(models);
    let push = controller_frame::Frame::Hashing(proto::HashingPush { models });
    proto::ControllerFrame {
        seq,
        term: 1,
        gateways: Some(0),
        serving_window: Some(0),
        frame: Some(push),
    }
}

async fn welcomed_reading(session: &mut Opened, name: &str) -> proto::Welcome {
    session.send(reading(name)).await;
    match session.frame().await.frame {
        Some(controller_frame::Frame::Welcome(welcome)) => welcome,
        other => panic!("a Welcome answers a Hello: {other:?}"),
    }
}

#[tokio::test]
async fn a_welcome_lists_each_models_block_size_of_record() {
    let (bed, tables) = leading().await;
    block_size_of_record(&tables, "model-b", Some(256));
    block_size_of_record(&tables, "model-a", Some(64));

    let mut session = open(bed.addr).await;
    let welcome = session.welcomed(1).await;
    let sorted = [("model-a", 64), ("model-b", 256)];
    assert_eq!(welcome.hashing, listed(&sorted));
}

/// Learned, corrected and dropped sizes push whole on the next pass; unchanged passes and
/// non-`reads_counts` sessions send nothing.
#[tokio::test]
async fn a_block_size_that_moves_behind_a_welcome_is_told_at_the_sweeps_next_pass() {
    let (mut bed, tables) = leading().await;
    let pass = || bed.shared.gateways.sweep(Instant::now());

    let mut session = open(bed.addr).await;
    let welcome = welcomed_reading(&mut session, GATEWAY).await;
    assert!(welcome.hashing.is_empty(), "{welcome:?}");
    let mut unread = open_as(bed.addr, "gateway-b").await;
    unread.welcomed_as("gateway-b", 1).await;

    block_size_of_record(&tables, "model-b", Some(64));
    block_size_of_record(&tables, "model-a", Some(256));
    // Welcomed behind the move and ahead of the pass: its Welcome already states the sizes.
    let mut late = open_as(bed.addr, "gateway-c").await;
    let welcome = welcomed_reading(&mut late, "gateway-c").await;
    pass();
    let learned = [("model-a", 256), ("model-b", 64)];
    assert_eq!(session.frame().await, sizes_told(2, &learned));
    assert_eq!(welcome.hashing, listed(&learned));

    // Unchanged pass sends nothing, so sequence numbers stay consecutive.
    pass();
    block_size_of_record(&tables, "model-a", None);
    block_size_of_record(&tables, "model-a", Some(16));
    pass();
    let corrected = [("model-a", 16), ("model-b", 64)];
    assert_eq!(session.frame().await, sizes_told(3, &corrected));
    assert_eq!(late.frame().await, sizes_told(2, &corrected));

    block_size_of_record(&tables, "model-a", None);
    block_size_of_record(&tables, "model-b", None);
    pass();
    assert_eq!(session.frame().await, sizes_told(4, &[]));

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(unread.frame().await, not_leader(2, 1, ""));
}

/// Forgetting a model with no size of record moves no epoch and wakes no session.
#[tokio::test]
async fn a_model_that_leaves_with_no_block_size_of_record_tells_no_gateway() {
    let (mut bed, tables) = leading().await;
    let mut session = open(bed.addr).await;
    welcomed_reading(&mut session, GATEWAY).await;
    let resized = bed.shared.gateways.resized();

    block_size_of_record(&tables, "model-a", None);
    bed.shared.gateways.sweep(Instant::now());
    let woken = resized.has_changed().expect("the table stands");
    assert!(!woken, "a model with no size of record left: no size moved");

    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(session.frame().await, not_leader(2, 1, ""));
}

#[tokio::test]
async fn a_pass_under_a_later_term_ends_the_session_and_tells_it_no_size() {
    let (mut bed, tables) = leading().await;
    let mut session = open(bed.addr).await;
    welcomed_reading(&mut session, GATEWAY).await;

    // No step is published: the pass's wake is the session's first notice of the new term.
    assert!(bed.elector.release().expect("the release"));
    let taken = bed.elector.tick(Instant::now()).expect("the take");
    assert_eq!(taken, TickOutcome::Acquired { term: 2 });
    block_size_of_record(&tables, "model-a", Some(64));
    bed.shared.gateways.sweep(Instant::now());
    let ended = "this controller leads under term 2 now and welcomed the session under term 1: say Hello again";
    assert_eq!(session.status().await, (Code::Aborted, ended.to_owned()));
}

/// Over-4 MiB lists are cut, warning once per `Welcome` and once per sweep pass.
#[tokio::test]
async fn a_welcome_and_a_push_bound_hashing_within_the_session_frame_limit() {
    const LIMIT: usize = 4 * 1024 * 1024;
    // More than a frame's envelope and one model of the list take.
    const ROOM: usize = 512;
    let logs = CapturedLogs::start();
    let (bed, tables) = leading().await;
    let total = 17_000;
    let pad = "a".repeat(247);
    for model in 0..total {
        block_size_of_record(&tables, &format!("m-{model:06}-{pad}"), Some(256));
    }

    let mut session = open(bed.addr).await;
    session.send(reading(GATEWAY)).await;
    let welcome = session.frame().await;
    let Some(controller_frame::Frame::Welcome(welcomed)) = &welcome.frame else {
        panic!("a Welcome answers a Hello: {welcome:?}");
    };
    let told = welcomed.hashing.len();
    assert!(told < total, "{told}");
    let size = welcome.encoded_len();
    assert!(size <= LIMIT && size > LIMIT - ROOM, "{size}");
    let text = logs.text();
    let welcome_warn = format!("gateway=gateway-a told={told} left_out={}", total - told);
    assert_eq!(text.matches(&welcome_warn).count(), 1, "{text}");
    assert_eq!(
        text.matches("the gateway is told no size for the models left out")
            .count(),
        1,
        "{text}"
    );

    let mut second = open_as(bed.addr, "gateway-b").await;
    welcomed_reading(&mut second, "gateway-b").await;

    block_size_of_record(&tables, "m-000000", Some(16));
    bed.shared.gateways.sweep(Instant::now());
    let push = session.frame().await;
    let second_push = second.frame().await;
    let Some(controller_frame::Frame::Hashing(pushed)) = &push.frame else {
        panic!("a size that moved is told: {push:?}");
    };
    assert_eq!(second_push.frame, push.frame);
    assert_eq!(pushed.models[..1], listed(&[("m-000000", 16)]));
    let told = pushed.models.len();
    let size = push.encoded_len();
    assert!(size <= LIMIT && size > LIMIT - ROOM, "{size}");
    let text = logs.text();
    let push_counts = format!("told={told} left_out={}", total + 1 - told);
    assert_eq!(text.matches(&push_counts).count(), 1, "{text}");
    assert_eq!(
        text.matches("no reading gateway is told a size for the models left out")
            .count(),
        1,
        "{text}"
    );
    assert!(!text.contains("gateway=\"\""), "{text}");
}

#[tokio::test]
async fn a_complete_list_near_the_frame_limit_is_not_cut() {
    const LIMIT: usize = 4 * 1024 * 1024;
    let logs = CapturedLogs::start();
    let (mut bed, tables) = leading().await;
    let mut session = open(bed.addr).await;
    welcomed_reading(&mut session, GATEWAY).await;

    let total = 16_777;
    let pad = "a".repeat(230);
    for model in 0..total {
        block_size_of_record(&tables, &format!("m-{model:06}-{pad}"), Some(256));
    }
    bed.shared.gateways.sweep(Instant::now());
    let push = session.frame().await;
    let Some(controller_frame::Frame::Hashing(pushed)) = &push.frame else {
        panic!("a size that moved is told: {push:?}");
    };
    assert_eq!(pushed.models.len(), total);
    assert!(pushed.models.iter().all(|model| model.block_size == 256));
    assert_eq!(push.encoded_len(), 4_194_263);
    assert!(push.encoded_len() <= LIMIT);
    assert_eq!(logs.text().matches("left_out=").count(), 0);
    bed.shared.gateways.sweep(Instant::now());

    // Swap the last 239-byte entry for a 190-byte one so the Welcome frame sits between
    // 4 MiB - 64 and 4 MiB.
    block_size_of_record(&tables, &format!("m-{:06}-{pad}", total - 1), None);
    let shorter = format!("m-{:06}-{}", total - 1, "a".repeat(181));
    block_size_of_record(&tables, &shorter, Some(256));
    let mut second = open_as(bed.addr, "gateway-b").await;
    second.send(reading("gateway-b")).await;
    let welcome = second.frame().await;
    let Some(controller_frame::Frame::Welcome(welcomed)) = &welcome.frame else {
        panic!("a Welcome answers a Hello: {welcome:?}");
    };
    assert_eq!(welcomed.hashing.len(), total);
    let size = welcome.encoded_len();
    assert!(size <= LIMIT && size > LIMIT - 64, "{size}");
    assert_eq!(logs.text().matches("left_out=").count(), 0);

    // The pass with nothing moved told the first session nothing: this is its next frame.
    assert!(bed.elector.release().expect("the release"));
    bed.step("", 1);
    assert_eq!(session.frame().await, not_leader(3, 1, ""));
}

#[test]
fn a_frame_whose_envelope_grew_drops_the_models_that_no_longer_fit() {
    use prost::encoding::message;

    use super::super::{max_member, trim_hashing};

    assert_eq!(max_member(128, 1, 0, 0), max_member(1, 1, 0, 0) - 1);
    assert_eq!(max_member(1, 1, 128, 0), max_member(1, 1, 127, 0) - 1);
    assert_eq!(max_member(1, 1, 0, 128), max_member(1, 1, 0, 127) - 1);
    let mut models = listed(&[("a", 16), ("b", 16), ("c", 16)]);
    let one = message::encoded_len(1, &models[0]);
    trim_hashing(&mut models, 3 * one, 3 * one - 1);
    assert_eq!(models, listed(&[("a", 16), ("b", 16)]));
    trim_hashing(&mut models, 2 * one, 2 * one);
    assert_eq!(models.len(), 2);
}

#[test]
fn a_snapshot_keeps_models_that_fit_when_gateway_count_drops_from_128_to_127() {
    use super::super::{hashing_snapshot, max_member, trim_hashing};

    let tables = KvTables::default();
    let pad = "a".repeat(230);
    for model in 0..16_776 {
        block_size_of_record(&tables, &format!("m-{model:06}-{pad}"), Some(256));
    }
    let last = format!("z-{}", "a".repeat(278));
    block_size_of_record(&tables, &last, Some(256));

    let snap = hashing_snapshot(&tables, 1);
    let mut at_127 = snap.models.to_vec();
    trim_hashing(&mut at_127, snap.bytes, max_member(2, 1, 127, 0));
    assert_eq!(at_127.len(), 16_777);
    let frame = proto::ControllerFrame {
        seq: 2,
        term: 1,
        gateways: Some(127),
        serving_window: Some(0),
        frame: Some(controller_frame::Frame::Hashing(proto::HashingPush {
            models: at_127,
        })),
    };
    assert_eq!(frame.encoded_len(), 4 * 1024 * 1024);

    let mut at_128 = snap.models.to_vec();
    trim_hashing(&mut at_128, snap.bytes, max_member(2, 1, 128, 0));
    assert_eq!(at_128.len(), 16_776);
}
