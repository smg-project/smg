use super::Miss;
use crate::plugins::grpc::runtime::PROMISE_MICROS;

#[test]
fn the_table_of_a_miss_row_by_row() {
    const LONG: u64 = PROMISE_MICROS + 1;
    let table = [
        (true, true, LONG, Miss::Held),
        (true, false, LONG, Miss::Held),
        (true, true, 1, Miss::Held),
        (false, false, LONG, Miss::Clamped),
        (false, false, 1, Miss::Clamped),
        (false, true, LONG, Miss::Own),
        (false, true, PROMISE_MICROS, Miss::Unread),
        (false, true, 1, Miss::Unread),
    ];
    for (stalled, own_bound, given, verdict) in table {
        assert_eq!(
            Miss::of(stalled, own_bound, given),
            verdict,
            "stalled {stalled}, own {own_bound}, given {given}"
        );
    }
}

#[test]
fn grpc_plugin_name_bounds_refuse_oversized_and_overflow_and_reuse_admitted() {
    use std::path::PathBuf;

    use super::{check, GrpcPluginSpec, LoadError, Plugin, Runtime, Transport};
    use crate::{
        names::{intern_plugin, tests::with_plugin_cap, MAX_PLUGIN_NAME_BYTES},
        plugins::shared::OpenDecisions,
    };

    let spec_named = |name: String| {
        GrpcPluginSpec::new(
            name,
            Transport::Unix {
                path: PathBuf::from("/nonexistent/plugin.sock"),
                peer_uid: None,
            },
        )
    };
    let runtime = Runtime::new(&OpenDecisions::new()).expect("grpc plugin runtime");

    let ((), held) = with_plugin_cap(2, || {
        let long = "p".repeat(MAX_PLUGIN_NAME_BYTES + 1);
        match check(&spec_named(long.clone())) {
            Err(LoadError::Spec(why)) => assert!(why.contains("256"), "{why}"),
            other => panic!("expected oversized plugin name refusal, got {other:?}"),
        }
        match Plugin::load(&runtime, spec_named(long)) {
            Err(LoadError::Spec(why)) => assert!(why.contains("256"), "{why}"),
            other => panic!("expected Plugin::load oversized refusal, got {other:?}"),
        }
        assert!(intern_plugin("grpc-0").is_ok());
        assert!(intern_plugin("grpc-1").is_ok());
        match Plugin::load(&runtime, spec_named("grpc-2".to_owned())) {
            Err(LoadError::Spec(why)) => assert!(why.contains("2 distinct plugin names"), "{why}"),
            other => panic!("expected Plugin::load cap refusal, got {other:?}"),
        }
        check(&spec_named("grpc-0".to_owned())).expect("admitted name still passes check at cap");
    });
    assert_eq!(held, 2, "refused plugin names must consume no slots");
}

#[test]
fn failed_grpc_plugin_open_consumes_no_name_slot() {
    use std::path::PathBuf;

    use super::{GrpcPluginSpec, LoadError, Plugin, Runtime, Transport};
    use crate::{names::tests::with_plugin_cap, plugins::shared::OpenDecisions};

    let runtime = Runtime::new(&OpenDecisions::new()).expect("grpc plugin runtime");
    let ((), held) = with_plugin_cap(2, || {
        for i in 0..4 {
            let spec = GrpcPluginSpec::new(
                format!("grpc-failed-open-{i}"),
                Transport::Unix {
                    path: PathBuf::from("/nonexistent/smg-plugin-open-fail.sock"),
                    peer_uid: None,
                },
            );
            match Plugin::load(&runtime, spec) {
                Err(LoadError::Connect(_)) => {}
                other => panic!("attempt {i}: expected Connect error, got {other:?}"),
            }
        }
    });
    assert_eq!(held, 0, "failed gRPC open must consume no name slot");
}
