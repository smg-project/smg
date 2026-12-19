//! Start-up integration tests: the gateway binary, started with a configuration, accepts or refuses it

mod admin_listener_startup_test;
mod allocator_artifact_test;
mod connection_limit_startup_test;
mod control_plane_key_file_startup_test;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod controller_routers_startup_test;
mod dp_aware_startup_test;
mod health_check_knobs_startup_test;
mod listener_ports_startup_test;
mod log_dir_startup_test;
mod mesh_tls_startup_test;
mod numeric_flag_bounds_startup_test;
mod policy_spec_check_startup_test;
mod policy_spec_print_startup_test;
mod policy_spec_watch_startup_test;
mod prefill_admission_beside_a_spec_startup_test;
mod priority_scheduler_config_startup_test;
mod rdma_listen_ip_startup_test;
mod require_peer_tls_startup_test;
mod secrets_auto_reload_startup_test;
mod secrets_reload_startup_test;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod spec_cli_test;
mod tls_connection_limit_startup_test;
mod tokenizer_paths_startup_test;
