use std::time::Duration;

use super::ServicerConfig;
use crate::{
    ServicerError, DEFAULT_ENGINE_PREFILL_TOKENS_PER_SEC, DEFAULT_ENGINE_SILENCE_TIMEOUT,
    DEFAULT_ENGINE_STARTUP_CEILING, DEFAULT_ENGINE_STARTUP_TIMEOUT,
};

fn valid() -> ServicerConfig {
    ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "tcp://127.0.0.1:1")
}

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

#[test]
fn no_prefill_allowance_is_valid() {
    let mut config = valid();
    config.engine_prefill_tokens_per_sec = 0;
    config.validate().expect("valid");
}

#[test]
fn a_metrics_bind_address_is_optional_and_its_own() {
    let mut config = valid();
    config.metrics_bind_address = Some("127.0.0.1:0".to_string());
    config.validate().expect("valid: two ephemeral ports");
    config.metrics_bind_address = Some("[::]:9000".to_string());
    config.validate().expect("valid");
}

#[test]
fn an_ipc_handshake_and_no_ceiling_are_valid() {
    let mut config = valid();
    config.handshake_address = "ipc:///tmp/handshake".to_string();
    config.engine_startup_ceiling = None;
    config.validate().expect("valid");
}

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

#[test]
fn ipc_endpoints_with_empty_paths_or_reserved_smg_names_are_rejected() {
    for invalid_base in [
        "ipc://",
        "ipc:///tmp/.smg-engine",
        "ipc:///tmp/.smg",
        "ipc:///tmp/.smg-",
    ] {
        let config = ServicerConfig::new("127.0.0.1:0", invalid_base, "tcp://127.0.0.1:1");
        assert!(
            matches!(config.validate(), Err(ServicerError::InvalidConfig(_))),
            "expected base {invalid_base} to be rejected"
        );
    }
    for invalid_hs in ["ipc://", "ipc:///tmp/.smg-handshake"] {
        let config = ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", invalid_hs);
        assert!(
            matches!(config.validate(), Err(ServicerError::InvalidConfig(_))),
            "expected handshake {invalid_hs} to be rejected"
        );
    }
    let allowed = ServicerConfig::new(
        "127.0.0.1:0",
        "ipc:///tmp/.smg-dir/engine",
        "ipc:///tmp/.smg-dir/handshake",
    );
    allowed.validate().expect("parent directory name is free");
}

#[cfg(unix)]
#[test]
fn ipc_endpoints_without_side_name_room_in_sun_path_are_rejected() {
    use std::os::unix::net::SocketAddr;

    let max_hsock = (1..200)
        .map(|n| format!("/{}/hsock", "d".repeat(n)))
        .take_while(|p| SocketAddr::from_pathname(p).is_ok())
        .last()
        .unwrap();
    let cfg = ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/e", format!("ipc://{max_hsock}"));
    assert!(
        matches!(cfg.validate(), Err(ServicerError::InvalidConfig(_))),
        "max-length 5-byte hsock leaves no room for .smg-?"
    );

    let fit_hsock = max_hsock.replacen("/d", "/", 1);
    ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/e", format!("ipc://{fit_hsock}"))
        .validate()
        .expect("1 byte shorter fits .smg-?");

    let fit_6 = fit_hsock.replace("hsock", "h.sock");
    ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/e", format!("ipc://{fit_6}"))
        .validate()
        .expect("max-length 6-byte name fits .smg-?");

    let root_hs = ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/e", "ipc:///");
    assert!(matches!(
        root_hs.validate(),
        Err(ServicerError::InvalidConfig(_))
    ));

    let max_base = (1..200)
        .map(|n| format!("/{}/e", "d".repeat(n)))
        .take_while(|b| SocketAddr::from_pathname(format!("{b}-out.sock")).is_ok())
        .last()
        .unwrap();
    ServicerConfig::new(
        "127.0.0.1:0",
        format!("ipc://{max_base}"),
        "tcp://127.0.0.1:1",
    )
    .validate()
    .expect("exact max -out.sock fits");
    let over_base = ServicerConfig::new(
        "127.0.0.1:0",
        format!("ipc://{max_base}x"),
        "tcp://127.0.0.1:1",
    );
    assert!(matches!(
        over_base.validate(),
        Err(ServicerError::InvalidConfig(_))
    ));
}
