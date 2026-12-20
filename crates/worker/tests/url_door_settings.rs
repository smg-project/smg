//! The settings a host states to the worker URL door are the process's, so this case has a test
//! program to itself.

#![cfg(feature = "runtime")]

use smg_worker::identity::url_door::{
    set_door_settings, unset_door_settings, worker_url_refusal, DoorSettings,
    GRPCS_NEEDS_TLS_SETTINGS, ONLY_GRPCS_WORKERS,
};

#[test]
fn a_host_states_the_doors_settings_once_and_takes_them_back() {
    const GRPCS: &str = "grpcs://engine.example:8443";
    const PLAIN: &str = "grpc://engine.example:8000";
    let reason = |url| worker_url_refusal(url).map(|refusal| refusal.reason);

    assert_eq!(reason(GRPCS).as_deref(), Some(GRPCS_NEEDS_TLS_SETTINGS));
    assert_eq!(reason(PLAIN), None);

    let strict = DoorSettings {
        grpcs: true,
        tls_only: true,
    };
    set_door_settings(strict).expect("the first statement");
    assert_eq!(reason(GRPCS), None);
    assert_eq!(reason(PLAIN).as_deref(), Some(ONLY_GRPCS_WORKERS));
    let open = DoorSettings {
        grpcs: true,
        tls_only: false,
    };
    assert_eq!(set_door_settings(open), Err(open));
    assert_eq!(reason(PLAIN).as_deref(), Some(ONLY_GRPCS_WORKERS));

    unset_door_settings();
    assert_eq!(reason(GRPCS).as_deref(), Some(GRPCS_NEEDS_TLS_SETTINGS));
    assert_eq!(reason(PLAIN), None);
    set_door_settings(open).expect("the statement of the next start");
    assert_eq!(reason(GRPCS), None);
    assert_eq!(reason(PLAIN), None);
}
