use std::time::Duration;

use super::{OneAddress, Publisher, ServicerConfig};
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
        ("tcp://[::1]:5557", "ipc:///tmp/kv-replay.sock"),
    ] {
        config
            .validate_with_publisher(&bound(endpoint, replay_endpoint))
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
        match config.validate_with_publisher(&bound(endpoint, replay_endpoint)) {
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
        no_engines.validate_with_publisher(&bound("", "")),
        Err(ServicerError::InvalidConfig(message)) if message == "engine_count must be positive"
    ));

    // With no TLS a publisher on every interface serves subscribers on
    // other hosts.
    config.tls = None;
    config
        .validate_with_publisher(&bound("tcp://*:5557", "tcp://*:5558"))
        .unwrap();
}

/// A publisher whose engine binds whatever its `endpoint` names.
fn bound<'a>(endpoint: &'a str, replay_endpoint: &'a str) -> Publisher<'a> {
    Publisher {
        endpoint,
        replay_endpoint,
        ranks: 1,
        one_address: OneAddress::Binds,
        binds_ipv6: true,
    }
}

/// Whether the publisher of the engine `one_address` is of binds an IPv6
/// address, as the engine's servicer says it: vLLM's and SGLang's do not.
fn binds_ipv6(one_address: OneAddress) -> bool {
    !matches!(
        one_address,
        OneAddress::Connects("vLLM") | OneAddress::BindsWhenTold { .. }
    )
}

/// With several data-parallel ranks each rank has a publisher of its own.
/// On an `ipc://` path the servicer reaches the first rank's alone: vLLM
/// and TokenSpeed refuse a later rank there, SGLang moves it to a path the
/// relay does not read. Under TLS, where an `ipc://` path is what the
/// other refusals name, such a path is refused for several ranks, and the
/// refusal says what is left for the engine. One rank keeps its path.
/// Without TLS nothing changes.
#[test]
fn a_servicer_under_tls_refuses_one_ipc_path_for_several_ranks() {
    const SAID: &str = "cannot be an ipc:// path when the servicer serves under TLS with 2 \
                        data-parallel ranks: each rank has a publisher of its own, and the \
                        servicer reaches the first alone on an ipc:// path;";
    const NEXT_PORT: &str = "use a loopback tcp:// address: each rank takes the next port";
    let vllm = OneAddress::Connects("vLLM");
    let told = OneAddress::BindsWhenTold { told: Some(true) };
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));
    let check = |config: &ServicerConfig, endpoint, replay_endpoint, ranks, one_address| {
        config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint,
            ranks,
            one_address,
            binds_ipv6: binds_ipv6(one_address),
        })
    };

    for (endpoint, replay_endpoint, ranks, one_address) in [
        ("ipc:///tmp/kv.sock", "ipc:///tmp/kv-replay.sock", 1, vllm),
        ("", "", 2, vllm),
        // A rank takes the port after its predecessor's.
        ("tcp://127.0.0.1:5557", "tcp://127.0.0.1:5567", 2, told),
        ("tcp://127.0.0.1:5557", "", 4, OneAddress::Binds),
    ] {
        check(&config, endpoint, replay_endpoint, ranks, one_address).unwrap_or_else(|error| {
            panic!("{endpoint} with {replay_endpoint} for {ranks} ranks is refused: {error}")
        });
    }

    for (endpoint, replay_endpoint, one_address, field, instead) in [
        (
            "ipc:///tmp/kv.sock",
            "",
            vllm,
            "kv_events_endpoint",
            "leave --kv-events-config out to serve without KV events",
        ),
        (
            "ipc:///tmp/kv.sock",
            "",
            OneAddress::BindsWhenTold { told: None },
            "kv_events_endpoint",
            "use a loopback tcp:// address with \"bind\": true (SGLang 0.5.23 and later): each \
             rank takes the next port",
        ),
        (
            "ipc:///tmp/kv.sock",
            "",
            OneAddress::Binds,
            "kv_events_endpoint",
            NEXT_PORT,
        ),
        (
            "tcp://127.0.0.1:5557",
            "ipc:///tmp/kv-replay.sock",
            told,
            "kv_events_replay_endpoint",
            NEXT_PORT,
        ),
    ] {
        match check(&config, endpoint, replay_endpoint, 2, one_address) {
            Err(ServicerError::InvalidConfig(message)) => {
                assert_eq!(message, format!("{field} {SAID} {instead}"));
            }
            other => panic!("{endpoint} with {replay_endpoint} of {one_address:?}: {other:?}"),
        }
    }

    config.tls = None;
    check(&config, "ipc:///tmp/kv.sock", "", 2, vllm).unwrap();
}

/// A refusal names the addresses that work, and with several
/// data-parallel ranks an `ipc://` path is not one: the launch after it
/// would be refused for the path. So the refusal of an address for several
/// ranks names what is left for them. vLLM has nothing left, and is told
/// to serve without KV events at the first refusal.
#[test]
fn a_refusal_under_tls_names_what_works_for_several_ranks() {
    const PLAIN_TEXT: &str = "the publisher sends the token ids of cached prompts in plain text";
    const NOTHING_LEFT: &str = "and an ipc:// path reaches the first rank alone; leave \
                                --kv-events-config out to serve without KV events";
    const TOLD: &str = "a loopback tcp:// address with \"bind\": true";
    let vllm = OneAddress::Connects("vLLM");
    let sglang = OneAddress::BindsWhenTold { told: None };
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));

    for (endpoint, replay_endpoint, ranks, one_address, said) in [
        (
            "tcp://*:5557",
            "",
            2,
            vllm,
            format!(
                "kv_events_endpoint has no address left when the servicer serves under TLS \
                 with 2 data-parallel ranks: {PLAIN_TEXT}, {NOTHING_LEFT}"
            ),
        ),
        (
            "tcp://127.0.0.1:5557",
            "",
            2,
            vllm,
            format!(
                "kv_events_endpoint has no address left when the servicer serves under TLS \
                 with 2 data-parallel ranks: vLLM's publisher connects to a tcp:// address \
                 of one host, and binds nothing there, so no KV event would reach the \
                 servicer, {NOTHING_LEFT}"
            ),
        ),
        (
            "tcp://10.0.0.5:5557",
            "",
            2,
            sglang,
            format!(
                "kv_events_endpoint must be {TOLD} when the servicer serves under TLS with 2 \
                 data-parallel ranks: {PLAIN_TEXT}"
            ),
        ),
        (
            "tcp://127.0.0.1:5557",
            "",
            2,
            sglang,
            format!(
                "kv_events_endpoint must be {TOLD} when the servicer serves under TLS with 2 \
                 data-parallel ranks: SGLang's publisher connects to a tcp:// address of one \
                 host, unless told to bind (0.5.23 and later), and binds nothing there, so \
                 no KV event would reach the servicer"
            ),
        ),
        (
            "tcp://10.0.0.5:5557",
            "",
            3,
            OneAddress::Binds,
            format!(
                "kv_events_endpoint must be a loopback tcp:// address when the servicer \
                 serves under TLS with 3 data-parallel ranks: {PLAIN_TEXT}"
            ),
        ),
        (
            "",
            "tcp://*:5558",
            2,
            vllm,
            format!(
                "kv_events_replay_endpoint must be a loopback tcp:// address when the \
                 servicer serves under TLS with 2 data-parallel ranks: {PLAIN_TEXT}"
            ),
        ),
        // One rank is told of the path, as before.
        (
            "tcp://*:5557",
            "",
            1,
            vllm,
            format!(
                "kv_events_endpoint must be ipc://<path> when the servicer serves under TLS: \
                 {PLAIN_TEXT}"
            ),
        ),
    ] {
        let refused = config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint,
            ranks,
            one_address,
            binds_ipv6: binds_ipv6(one_address),
        });
        match refused {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(message, said),
            other => panic!("{endpoint} with {replay_endpoint} for {ranks} ranks: {other:?}"),
        }
    }
}

/// TokenSpeed's publisher binds an address with `::` in it, and gives each
/// rank the port after its predecessor's. Under TLS the loopback address of
/// IPv6 serves its several ranks: it passes, and every refusal of another
/// address for them names it. Nothing tells such a launch to serve without
/// KV events. vLLM's publisher binds no IPv6, and has no address left.
#[test]
fn a_refusal_under_tls_names_the_ipv6_loopback_for_several_ranks_of_tokenspeed() {
    const UNDER_TLS: &str = "when the servicer serves under TLS with 2 data-parallel ranks";
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));
    let check = |endpoint, replay_endpoint, one_address| {
        config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint,
            ranks: 2,
            one_address,
            binds_ipv6: binds_ipv6(one_address),
        })
    };
    let tokenspeed = OneAddress::Connects("TokenSpeed");

    check("tcp://[::1]:5557", "", tokenspeed).unwrap();
    check("tcp://[::1]:5557", "tcp://[::1]:5567", tokenspeed).unwrap();

    for (endpoint, said) in [
        (
            "tcp://*:5557",
            format!(
                "kv_events_endpoint must be tcp://[::1]:<port> {UNDER_TLS}: the publisher \
                 sends the token ids of cached prompts in plain text"
            ),
        ),
        (
            "tcp://127.0.0.1:5557",
            format!(
                "kv_events_endpoint must be tcp://[::1]:<port> {UNDER_TLS}: TokenSpeed's \
                 publisher connects to a tcp:// address of one host, unless the address has \
                 :: in it, and binds nothing there, so no KV event would reach the servicer"
            ),
        ),
        (
            "ipc:///tmp/kv-events.sock",
            format!(
                "kv_events_endpoint cannot be an ipc:// path {UNDER_TLS}: each rank has a \
                 publisher of its own, and the servicer reaches the first alone on an ipc:// \
                 path; use tcp://[::1]:<port>: each rank takes the next port"
            ),
        ),
    ] {
        match check(endpoint, "", tokenspeed) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(message, said),
            other => panic!("{endpoint}: {other:?}"),
        }
    }

    // vLLM's publisher would not bind that address.
    match check("tcp://[::1]:5557", "", OneAddress::Connects("vLLM")) {
        Err(ServicerError::InvalidConfig(message)) => assert!(
            message.starts_with(&format!(
                "kv_events_endpoint has no address left {UNDER_TLS}: vLLM's publisher turns \
                 no IPv6 on"
            )),
            "{message}"
        ),
        other => panic!("vLLM at the loopback address of IPv6: {other:?}"),
    }
}

/// The loopback address of IPv6 stays on this host, so it passes the rule
/// that keeps the publisher there. vLLM's and SGLang's publishers turn no
/// IPv6 on for an address they are given: the bind fails, and the engine
/// ends there. Under TLS such an address is refused for them, as the
/// `endpoint` and as the `replay_endpoint`, with what works in its place.
/// A publisher that binds IPv6 keeps the address, and without TLS nothing
/// changes.
#[test]
fn a_servicer_under_tls_refuses_an_ipv6_address_a_publisher_does_not_bind() {
    const NO_IPV6: &str = "publisher turns no IPv6 on for an address it is given, and would \
                           not bind this one: its loopback address is 127.0.0.1";
    let vllm = OneAddress::Connects("vLLM");
    let told = OneAddress::BindsWhenTold { told: Some(true) };
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));
    let check = |config: &ServicerConfig, endpoint, replay_endpoint, ranks, one_address| {
        config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint,
            ranks,
            one_address,
            binds_ipv6: binds_ipv6(one_address),
        })
    };

    for (endpoint, replay_endpoint, ranks, one_address, said) in [
        (
            "tcp://[::1]:5557",
            "",
            1,
            vllm,
            format!(
                "kv_events_endpoint must be ipc://<path> when the servicer serves under TLS: \
                 vLLM's {NO_IPV6}"
            ),
        ),
        (
            "tcp://[::1]:5557",
            "",
            1,
            told,
            format!(
                "kv_events_endpoint must be ipc://<path>, or a loopback tcp:// address with \
                 \"bind\": true, when the servicer serves under TLS: SGLang's {NO_IPV6}"
            ),
        ),
        (
            "tcp://[::1]:5557",
            "",
            1,
            OneAddress::BindsWhenTold { told: None },
            format!(
                "kv_events_endpoint must be ipc://<path>, or a loopback tcp:// address with \
                 \"bind\": true, when the servicer serves under TLS: SGLang's {NO_IPV6}"
            ),
        ),
        (
            "tcp://[::1]:5557",
            "tcp://[::1]:5567",
            2,
            told,
            format!(
                "kv_events_endpoint must be a loopback tcp:// address with \"bind\": true \
                 when the servicer serves under TLS with 2 data-parallel ranks: SGLang's \
                 {NO_IPV6}"
            ),
        ),
        (
            "ipc:///tmp/kv-events.sock",
            "tcp://[::1]:5558",
            1,
            vllm,
            format!(
                "kv_events_replay_endpoint must be ipc://<path> or a loopback tcp:// address \
                 when the servicer serves under TLS: vLLM's {NO_IPV6}"
            ),
        ),
    ] {
        match check(&config, endpoint, replay_endpoint, ranks, one_address) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(message, said),
            other => panic!("{endpoint} with {replay_endpoint} of {one_address:?}: {other:?}"),
        }
    }

    // The address of IPv4 passes for them, and a publisher that binds IPv6
    // keeps the address of IPv6.
    check(
        &config,
        "tcp://127.0.0.1:5557",
        "tcp://127.0.0.1:5558",
        1,
        told,
    )
    .unwrap();
    check(
        &config,
        "tcp://[::1]:5557",
        "tcp://[::1]:5558",
        1,
        OneAddress::Connects("TokenSpeed"),
    )
    .unwrap();
    check(&config, "tcp://[::1]:5557", "", 1, OneAddress::Binds).unwrap();

    config.tls = None;
    check(&config, "tcp://[::1]:5557", "tcp://[::1]:5558", 1, vllm).unwrap();
}

/// SGLang 0.5.23 and later connect to their `endpoint` whatever it names
/// when `--kv-events-config` says `"bind": false`: an `ipc://` path too,
/// which they bind when left to themselves. The servicer's relay connects
/// as well, so no event would flow. Under TLS every `endpoint` is refused
/// with that word, and the refusal says what to write instead. A launch
/// with no publisher has nothing to refuse, an address another host
/// reaches is refused by that first, and without TLS nothing changes.
#[test]
fn a_servicer_under_tls_refuses_a_publisher_sglang_is_told_not_to_bind() {
    const SAID: &str = "kv_events_endpoint cannot go with \"bind\": false when the servicer \
                        serves under TLS: SGLang's publisher (0.5.23 and later) then connects \
                        to its endpoint, an ipc:// path too, and binds nothing there, so no KV \
                        event would reach the servicer; leave \"bind\" out for an ipc:// path, \
                        or say \"bind\": true";
    let told_not = OneAddress::BindsWhenTold { told: Some(false) };
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));
    let check = |config: &ServicerConfig, endpoint, replay_endpoint, one_address| {
        config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint,
            ranks: 1,
            one_address,
            binds_ipv6: binds_ipv6(one_address),
        })
    };

    for endpoint in [
        "ipc:///tmp/kv-events.sock",
        "tcp://127.0.0.1:5557",
        "tcp://[::1]:5557",
    ] {
        match check(&config, endpoint, "", told_not) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(message, SAID),
            other => panic!("{endpoint}: {other:?}"),
        }
    }
    // The same path passes where the launch says nothing: SGLang binds it.
    check(
        &config,
        "ipc:///tmp/kv-events.sock",
        "",
        OneAddress::BindsWhenTold { told: None },
    )
    .unwrap();
    // No publisher, and a replay address alone, which SGLang binds
    // whatever it is told.
    check(&config, "", "", told_not).unwrap();
    check(&config, "", "ipc:///tmp/kv-replay.sock", told_not).unwrap();

    match check(&config, "tcp://10.0.0.5:5557", "", told_not) {
        Err(ServicerError::InvalidConfig(message)) => assert!(
            message.ends_with("the publisher sends the token ids of cached prompts in plain text"),
            "{message}"
        ),
        other => panic!("an address of another host: {other:?}"),
    }

    config.tls = None;
    check(&config, "ipc:///tmp/kv-events.sock", "", told_not).unwrap();
}

/// Told not to bind with several ranks, SGLang is not sent to an `ipc://`
/// path: that reaches the first rank alone, and the next launch would be
/// refused for it. The refusal names the one address left, a loopback
/// `tcp://` address SGLang is told to bind, and a launch that follows it
/// passes.
#[test]
fn a_publisher_told_not_to_bind_is_told_what_works_for_several_ranks() {
    const SAID: &str = "kv_events_endpoint cannot go with \"bind\": false when the servicer \
                        serves under TLS: SGLang's publisher (0.5.23 and later) then connects \
                        to its endpoint, an ipc:// path too, and binds nothing there, so no KV \
                        event would reach the servicer; with 2 data-parallel ranks, say \
                        \"bind\": true with a loopback tcp:// address: each rank takes the \
                        next port";
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));
    let check = |endpoint, told| {
        config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint: "",
            ranks: 2,
            one_address: OneAddress::BindsWhenTold { told },
            binds_ipv6: false,
        })
    };

    for endpoint in ["ipc:///tmp/kv-events.sock", "tcp://127.0.0.1:5557"] {
        match check(endpoint, Some(false)) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(message, SAID),
            other => panic!("{endpoint}: {other:?}"),
        }
    }
    // What the refusal names passes. What the refusal for one rank names
    // does not: the path, with "bind" left out or true.
    check("tcp://127.0.0.1:5557", Some(true)).unwrap();
    for told in [None, Some(true)] {
        assert!(
            check("ipc:///tmp/kv-events.sock", told).is_err(),
            "{told:?}"
        );
    }
}

/// An engine's publisher connects to a `tcp://` address of one host, and
/// binds nothing there. The servicer's relay connects too, so no event
/// would flow, and nothing would say so. Under TLS such an `endpoint` is
/// refused, and the refusal names what works: for vLLM an `ipc://` path,
/// for TokenSpeed that or the loopback address of IPv6, which it binds,
/// for SGLang the path or a loopback address it is told to bind.
/// The replay address is bound whatever it names. Without TLS nothing
/// changes.
#[test]
fn a_servicer_under_tls_refuses_a_publisher_address_the_engine_only_connects_to() {
    const PLAIN_TEXT: &str = "the publisher sends the token ids of cached prompts in plain text";
    const SGLANG: &str = "ipc://<path>, or a loopback tcp:// address with \"bind\": true,";
    let vllm = OneAddress::Connects("vLLM");
    let told = OneAddress::BindsWhenTold { told: Some(true) };
    let not_told = OneAddress::BindsWhenTold { told: None };
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));
    let check = |config: &ServicerConfig, endpoint, replay_endpoint, one_address| {
        config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint,
            ranks: 1,
            one_address,
            binds_ipv6: binds_ipv6(one_address),
        })
    };

    for (endpoint, replay_endpoint, one_address) in [
        ("", "", vllm),
        ("ipc:///tmp/kv-events.sock", "", vllm),
        ("ipc:///tmp/kv-events.sock", "tcp://127.0.0.1:5558", vllm),
        // The rule of a publisher that binds IPv6 binds an address with
        // `::` in it.
        ("tcp://[::1]:5557", "", OneAddress::Connects("TokenSpeed")),
        ("ipc:///tmp/kv-events.sock", "", not_told),
        ("tcp://127.0.0.1:5557", "tcp://127.0.0.1:5558", told),
    ] {
        check(&config, endpoint, replay_endpoint, one_address).unwrap_or_else(|error| {
            panic!("{endpoint} with {replay_endpoint} of {one_address:?} is refused: {error}")
        });
    }

    for (endpoint, one_address, said) in [
        (
            "tcp://127.0.0.1:5557",
            vllm,
            "kv_events_endpoint must be ipc://<path> when the servicer serves under TLS: \
             vLLM's publisher connects to a tcp:// address of one host, and binds nothing \
             there, so no KV event would reach the servicer"
                .to_string(),
        ),
        (
            "tcp://localhost:5557",
            OneAddress::Connects("TokenSpeed"),
            "kv_events_endpoint must be ipc://<path> or tcp://[::1]:<port> when the \
             servicer serves under TLS: TokenSpeed's publisher connects to a tcp:// address \
             of one host, unless the address has :: in it, and binds nothing there, so no \
             KV event would reach the servicer"
                .to_string(),
        ),
        (
            "tcp://127.0.0.1:5557",
            not_told,
            format!(
                "kv_events_endpoint must be {SGLANG} when the servicer serves under TLS: \
                 SGLang's publisher connects to a tcp:// address of one host, unless told \
                 to bind (0.5.23 and later), and binds nothing there, so no KV event would \
                 reach the servicer"
            ),
        ),
        // An address another host reaches is refused by that, and the
        // refusal names what works for the engine.
        (
            "tcp://*:5557",
            vllm,
            format!(
                "kv_events_endpoint must be ipc://<path> when the servicer serves under TLS: \
                 {PLAIN_TEXT}"
            ),
        ),
        (
            "tcp://10.0.0.5:5557",
            told,
            format!(
                "kv_events_endpoint must be {SGLANG} when the servicer serves under TLS: \
                 {PLAIN_TEXT}"
            ),
        ),
    ] {
        match check(&config, endpoint, "", one_address) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(message, said),
            other => panic!("{endpoint} of {one_address:?}: {other:?}"),
        }
    }

    config.tls = None;
    check(&config, "tcp://127.0.0.1:5557", "", vllm).unwrap();
}

/// A publisher binds its replay address, and its `endpoint` where the
/// engine binds one. A bind may resolve no host name: libzmq 4.3.4 and
/// older resolve none. An engine given `tcp://localhost:5557` there would
/// end at its publisher's bind, after it loaded the model, with an error
/// that names no flag. Under TLS, where a loopback address is the one
/// `tcp://` address left, the name is refused for such an address, and the
/// refusal says how to write it. An engine that only connects to its
/// `endpoint` is told that first. Without TLS nothing changes.
#[test]
fn a_servicer_under_tls_refuses_localhost_for_an_address_a_publisher_binds() {
    const NO_NAME: &str = "publisher binds this address, and a bind may resolve no host name \
                           (libzmq 4.3.4 and older resolve none): write its loopback address \
                           as 127.0.0.1";
    const ON_THIS_HOST: &str = "ipc://<path> or a loopback tcp:// address";
    const UNDER_TLS: &str = "when the servicer serves under TLS";
    let vllm = OneAddress::Connects("vLLM");
    let tokenspeed = OneAddress::Connects("TokenSpeed");
    let told = OneAddress::BindsWhenTold { told: Some(true) };
    let mut config =
        ServicerConfig::new("127.0.0.1:0", "ipc:///tmp/engine", "ipc:///tmp/handshake");
    config.tls = Some(crate::ServicerTls::with_no_files(std::path::Path::new(
        "/tls",
    )));
    let check = |config: &ServicerConfig, endpoint, replay_endpoint, ranks, one_address| {
        config.validate_with_publisher(&Publisher {
            endpoint,
            replay_endpoint,
            ranks,
            one_address,
            binds_ipv6: binds_ipv6(one_address),
        })
    };

    for (endpoint, replay_endpoint, ranks, one_address, said) in [
        // SGLang, told to bind its endpoint.
        (
            "tcp://localhost:5557",
            "",
            1,
            told,
            format!(
                "kv_events_endpoint must be ipc://<path>, or a loopback tcp:// address with \
                 \"bind\": true, {UNDER_TLS}: SGLang's {NO_NAME}"
            ),
        ),
        (
            "tcp://localhost:5557",
            "",
            2,
            told,
            format!(
                "kv_events_endpoint must be a loopback tcp:// address with \"bind\": true \
                 {UNDER_TLS} with 2 data-parallel ranks: SGLang's {NO_NAME}"
            ),
        ),
        // The replay address, which every engine binds.
        (
            "ipc:///tmp/kv-events.sock",
            "tcp://localhost:5558",
            1,
            vllm,
            format!(
                "kv_events_replay_endpoint must be {ON_THIS_HOST} {UNDER_TLS}: vLLM's {NO_NAME}"
            ),
        ),
        (
            "tcp://127.0.0.1:5557",
            "tcp://localhost:5558",
            1,
            told,
            format!(
                "kv_events_replay_endpoint must be {ON_THIS_HOST} {UNDER_TLS}: SGLang's {NO_NAME}"
            ),
        ),
        // A publisher that binds IPv6 has two loopback addresses.
        (
            "",
            "tcp://localhost:5558",
            1,
            tokenspeed,
            format!(
                "kv_events_replay_endpoint must be {ON_THIS_HOST} {UNDER_TLS}: TokenSpeed's \
                 {NO_NAME} or [::1]"
            ),
        ),
        (
            "tcp://localhost:5557",
            "",
            1,
            OneAddress::Binds,
            format!(
                "kv_events_endpoint must be {ON_THIS_HOST} {UNDER_TLS}: the engine's {NO_NAME} \
                 or [::1]"
            ),
        ),
    ] {
        match check(&config, endpoint, replay_endpoint, ranks, one_address) {
            Err(ServicerError::InvalidConfig(message)) => assert_eq!(message, said),
            other => panic!("{endpoint} with {replay_endpoint} of {one_address:?}: {other:?}"),
        }
    }

    // vLLM connects to such an endpoint, and is told so.
    match check(&config, "tcp://localhost:5557", "", 1, vllm) {
        Err(ServicerError::InvalidConfig(message)) => assert!(
            message.contains("vLLM's publisher connects to a tcp:// address of one host"),
            "{message}"
        ),
        other => panic!("vLLM at localhost: {other:?}"),
    }

    // The address itself passes.
    check(
        &config,
        "tcp://127.0.0.1:5557",
        "tcp://127.0.0.1:5558",
        1,
        told,
    )
    .unwrap();
    check(&config, "", "tcp://[::1]:5558", 1, tokenspeed).unwrap();

    config.tls = None;
    check(
        &config,
        "tcp://localhost:5557",
        "tcp://localhost:5558",
        1,
        told,
    )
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
