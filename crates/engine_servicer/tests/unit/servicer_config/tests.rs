use std::time::Duration;

use super::ServicerConfig;
use crate::{
    ServicerError, DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC, DEFAULT_ENGINE_SILENCE_TIMEOUT,
    DEFAULT_ENGINE_STARTUP_CEILING, DEFAULT_ENGINE_STARTUP_TIMEOUT,
};

fn valid() -> ServicerConfig {
    ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "tcp://127.0.0.1:1")
}

/// What a lifecycle owner gets when it says nothing beyond the endpoints:
/// one engine, no tokenizer directory, the crate's start-up bounds and
/// its engine-silence bound.
#[test]
fn a_new_config_keeps_the_endpoints_and_carries_the_crate_defaults() {
    let config = valid();
    assert_eq!(config.bind_address, "127.0.0.1:0");
    assert_eq!(config.ipc_base_url, "ipc:///tmp/engine");
    assert_eq!(config.handshake_address, "tcp://127.0.0.1:1");
    assert_eq!(config.engine_count, 1);
    assert_eq!(config.tokenizer_dir, None);
    assert_eq!(
        config.engine_startup_timeout,
        DEFAULT_ENGINE_STARTUP_TIMEOUT
    );
    assert_eq!(
        config.engine_startup_ceiling,
        Some(DEFAULT_ENGINE_STARTUP_CEILING)
    );
    assert_eq!(
        config.engine_silence_timeout,
        DEFAULT_ENGINE_SILENCE_TIMEOUT
    );
    assert_eq!(config.engine_silence_timeout, Duration::from_secs(300));
    assert_eq!(
        config.engine_prefill_tokens_per_sec,
        DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC
    );
    let bounds = config.silence_bounds();
    assert_eq!(bounds.window, Duration::from_secs(300));
    assert_eq!(
        bounds.prefill_tokens_per_sec,
        DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC
    );
    assert_eq!(config.metrics_bind_address, None);
    config.validate().expect("the defaults are valid");
}

/// No prefill allowance (`0` tokens per second) is a valid choice: the
/// bound is then the silence window alone.
#[test]
fn no_prefill_allowance_is_valid() {
    let mut config = valid();
    config.engine_prefill_tokens_per_sec = 0;
    config.validate().expect("valid");
}

/// A metrics listener is opt-in: a `host:port` of its own, on a port
/// other than the gRPC one (two ephemeral ports are two ports).
#[test]
fn a_metrics_bind_address_is_optional_and_its_own() {
    let mut config = valid();
    config.metrics_bind_address = Some("127.0.0.1:0".to_string());
    config.validate().expect("valid: two ephemeral ports");
    config.metrics_bind_address = Some("[::]:9000".to_string());
    config.validate().expect("valid");
}

/// An IPC handshake endpoint (the tests' choice) and no ceiling are valid
/// too.
#[test]
fn an_ipc_handshake_and_no_ceiling_are_valid() {
    let mut config = valid();
    config.handshake_address = "ipc:///tmp/handshake".to_string();
    config.engine_startup_ceiling = None;
    config.validate().expect("valid");
}

/// Each check refuses with the message that names its field, the texts
/// the lifecycle owner shows as they were.
#[test]
fn validate_names_the_field_at_fault() {
    let refusal = |config: ServicerConfig| match config.validate() {
        Err(ServicerError::InvalidConfig(message)) => message,
        other => panic!("expected an invalid config, got {other:?}"),
    };
    let with = |edit: fn(&mut ServicerConfig)| {
        let mut config = valid();
        edit(&mut config);
        config
    };
    assert_eq!(
        refusal(with(|config| config.bind_address = "nope".to_string())),
        "bind_address must be host:port"
    );
    assert_eq!(
        refusal(with(
            |config| config.ipc_base_url = "/tmp/not-ipc".to_string()
        )),
        "ipc_base_url must be ipc://<path> or tcp://<host>:<port>"
    );
    assert_eq!(
        refusal(with(|config| {
            config.handshake_address = "udp://127.0.0.1:1".to_string();
        })),
        "handshake_address must be tcp://host:port or ipc://<path>"
    );
    assert_eq!(
        refusal(with(|config| config.engine_count = 0)),
        "engine_count must be positive"
    );
    assert_eq!(
        refusal(with(|config| config.engine_startup_timeout = Duration::ZERO)),
        "engine_startup_timeout must be positive"
    );
    assert_eq!(
        refusal(with(|config| {
            config.engine_startup_ceiling = Some(Duration::ZERO);
        })),
        "engine_startup_ceiling must be positive when set"
    );
    assert_eq!(
        refusal(with(|config| config.engine_silence_timeout = Duration::ZERO)),
        "engine_silence_timeout must be positive"
    );
    assert_eq!(
        refusal(with(|config| {
            config.metrics_bind_address = Some("nope".to_string());
        })),
        "metrics_bind_address must be host:port"
    );
    assert_eq!(
        refusal(with(|config| {
            config.bind_address = "127.0.0.1:50051".to_string();
            config.metrics_bind_address = Some("127.0.0.1:50051".to_string());
        })),
        "metrics_bind_address must differ from bind_address"
    );
    assert_eq!(
        refusal(with(|config| config.warmup_nonce = Some(String::new()))),
        "warmup_nonce must be ASCII letters and digits"
    );
    assert_eq!(
        refusal(with(|config| config.warmup_nonce = Some("a-b".to_string()))),
        "warmup_nonce must be ASCII letters and digits"
    );
}

/// A `tcp://<host>:<port>` base serves engines on other hosts: the handshake
/// binds at that same address and the data plane binds ephemeral ports on
/// `<host>`. Wildcards, port 0, userinfo, and a mismatched `handshake_address`
/// are refused before anything binds.
#[test]
fn tcp_ipc_base_url_validates_host_port_and_matches_handshake() {
    for address in [
        "tcp://10.0.0.5:13345",
        "tcp://[fd00::5]:13345",
        "tcp://leader:13345",
    ] {
        let config = ServicerConfig::new("127.0.0.1:0", address, address);
        config
            .validate()
            .unwrap_or_else(|err| panic!("expected {address} to be valid, got {err}"));
    }

    let mismatched = ServicerConfig::new(
        "127.0.0.1:0",
        "tcp://10.0.0.5:13345",
        "tcp://127.0.0.1:13345",
    );
    match mismatched.validate() {
        Err(ServicerError::InvalidConfig(message)) => {
            assert_eq!(message, "handshake_address must match tcp:// ipc_base_url");
        }
        other => panic!("expected mismatched handshake refusal, got {other:?}"),
    }

    for invalid_tcp in [
        "tcp://*:13345",
        "tcp://0.0.0.0:13345",
        "tcp://[::]:13345",
        "tcp://10.0.0.5:0",
        "tcp://10.0.0.5",
        "tcp://secret@10.0.0.5:13345",
    ] {
        let config = ServicerConfig::new("127.0.0.1:0", invalid_tcp, invalid_tcp);
        assert!(
            matches!(config.validate(), Err(ServicerError::InvalidConfig(_))),
            "expected {invalid_tcp} to be rejected"
        );
    }
}

/// Under TLS the engine's KV-event publisher stays on the servicer's host
/// too: its events carry the token ids of cached prompts in plain text, to
/// any subscriber. Without TLS such an address is taken, as before.
#[test]
fn a_servicer_under_tls_keeps_the_kv_event_publisher_on_its_host() {
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));

    for (endpoint, replay_endpoint) in [
        ("", ""),
        ("ipc:///tmp/kv-events.sock", ""),
        ("tcp://127.0.0.1:5557", "tcp://127.0.0.1:5558"),
        ("tcp://localhost:5557", ""),
        ("tcp://[::1]:5557", "ipc:///tmp/kv-replay.sock"),
    ] {
        config
            .validate_with_publisher(endpoint, replay_endpoint)
            .unwrap_or_else(|error| {
                panic!("{endpoint} with {replay_endpoint} is refused: {error}")
            });
    }

    for (endpoint, replay_endpoint, field) in [
        ("tcp://*:5557", "", "kv_events_endpoint"),
        ("tcp://0.0.0.0:5557", "", "kv_events_endpoint"),
        ("tcp://[::]:5557", "", "kv_events_endpoint"),
        ("tcp://10.0.0.5:5557", "", "kv_events_endpoint"),
        (
            "ipc:///tmp/kv-events.sock",
            "tcp://*:5558",
            "kv_events_replay_endpoint",
        ),
        ("", "tcp://node:5558", "kv_events_replay_endpoint"),
    ] {
        match config.validate_with_publisher(endpoint, replay_endpoint) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(
                message,
                format!(
                    "{field} must be ipc://<path> or a loopback tcp:// address when the \
                     servicer serves under TLS: the publisher sends the token ids of cached \
                     prompts in plain text"
                )
            ),
            other => panic!("{endpoint} with {replay_endpoint}: {other:?}"),
        }
    }

    // The configuration's own checks run with it.
    let mut no_engines = config.clone();
    no_engines.engine_count = 0;
    assert!(matches!(
        no_engines.validate_with_publisher("", ""),
        Err(ServicerError::InvalidConfig(message)) if message == "engine_count must be positive"
    ));

    // With no TLS a publisher on every interface serves subscribers on
    // other hosts.
    config.tls = None;
    config
        .validate_with_publisher("tcp://*:5557", "tcp://*:5558")
        .unwrap();
}

/// Under TLS the engine's wire stays on the servicer's host: it carries the
/// requests in plain text, and an address another host reaches would be a
/// way around the listener's rules. Without TLS such an address is taken,
/// as before.
#[test]
fn a_servicer_under_tls_keeps_the_engines_wire_on_its_host() {
    use smg_peer_tls::PeerTlsFiles;

    use crate::{CallerRule, ServicerTls};

    let under_tls = |ipc_base_url: &str, handshake_address: &str| {
        let mut config = ServicerConfig::new("127.0.0.1:0", ipc_base_url, handshake_address);
        config.tls = Some(ServicerTls::new(
            PeerTlsFiles {
                cert_chain: "/tls/chain.pem".into(),
                private_key: "/tls/key.pem".into(),
                roots: vec!["/tls/roots.pem".into()],
                deny_list: None,
                allow_list: None,
            },
            vec![CallerRule::new(
                "spiffe://example/router",
                ["/vllm.grpc.engine.VllmEngine/Generate"],
            )],
        ));
        config.validate()
    };

    for (ipc_base_url, handshake_address) in [
        ("ipc:///tmp/engine", "ipc:///tmp/handshake"),
        ("ipc:///tmp/engine", "tcp://127.0.0.1:13345"),
        ("tcp://127.0.0.1:13345", "tcp://127.0.0.1:13345"),
        ("tcp://[::1]:13345", "tcp://[::1]:13345"),
        ("tcp://localhost:13345", "tcp://localhost:13345"),
    ] {
        under_tls(ipc_base_url, handshake_address).unwrap_or_else(|error| {
            panic!("{ipc_base_url} with {handshake_address} is refused: {error}")
        });
    }

    for (ipc_base_url, handshake_address, field) in [
        (
            "tcp://10.0.0.5:13345",
            "tcp://10.0.0.5:13345",
            "ipc_base_url",
        ),
        ("tcp://leader:13345", "tcp://leader:13345", "ipc_base_url"),
        (
            "tcp://[fd00::5]:13345",
            "tcp://[fd00::5]:13345",
            "ipc_base_url",
        ),
        (
            "ipc:///tmp/engine",
            "tcp://10.0.0.5:13345",
            "handshake_address",
        ),
    ] {
        match under_tls(ipc_base_url, handshake_address) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(
                message,
                format!(
                    "{field} must be ipc://<path> or a loopback tcp:// address when the \
                     servicer serves under TLS: the engine's wire is plain text"
                )
            ),
            other => panic!("{ipc_base_url} with {handshake_address}: {other:?}"),
        }
    }

    // With no TLS the same address serves engines on other hosts.
    ServicerConfig::new(
        "127.0.0.1:0",
        "tcp://10.0.0.5:13345",
        "tcp://10.0.0.5:13345",
    )
    .validate()
    .expect("a remote engine address without TLS");
}
