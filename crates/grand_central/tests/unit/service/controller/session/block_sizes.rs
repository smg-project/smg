use super::{counts::reading, *};
use crate::worker_host::{tests::block_size_of_record, KvTables};

/// Leading bed in its first grace period, where frames state gateway count 0.
async fn leading() -> (Bed, Arc<KvTables>) {
    let mut bed = bed(PATIENT).await;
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

fn sizes_told(seq: u64, models: &[(&str, u32)]) -> proto::ControllerFrame {
    let models = listed(models);
    let push = controller_frame::Frame::Hashing(proto::HashingPush { models });
    proto::ControllerFrame {
        seq,
        term: 1,
        gateways: Some(0),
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

#[tokio::test]
async fn a_welcome_and_a_push_bound_hashing_within_the_session_frame_limit() {
    const LIMIT: usize = 4 * 1024 * 1024;
    const ROOM: usize = 512;
    let logs = CapturedLogs::start();
    let (bed, tables) = leading().await;
    let total = 17_000;
    let pad = "a".repeat(247);
    for model in 0..total {
        block_size_of_record(&tables, &format!("m-{model:06}-{pad}"), Some(256));
    }
    let left_out = |total: usize, told: usize| {
        let line = format!("told={told} left_out={}", total - told);
        logs.text().matches(&line).count()
    };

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
    assert_eq!(left_out(total, told), 1);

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
    assert_eq!(left_out(total + 1, told), 1);
}

#[tokio::test]
async fn a_complete_list_near_the_frame_limit_is_not_cut() {
    const LIMIT: usize = 4 * 1024 * 1024;
    let logs = CapturedLogs::start();
    let (bed, tables) = leading().await;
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
    assert_eq!(push.encoded_len(), 4_194_261);
    assert!(push.encoded_len() <= LIMIT);
    assert_eq!(logs.text().matches("left_out=").count(), 0);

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
}
