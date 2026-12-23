//! The command-line settings and credential for worker discovery.

use std::{
    collections::HashMap,
    ffi::OsString,
    fmt, fs,
    path::{Path, PathBuf},
};

use clap::{
    builder::{StringValueParser, TypedValueParser},
    ArgAction, ValueEnum,
};
use rustls::{
    pki_types::{pem::PemObject, CertificateDer},
    RootCertStore,
};
use smg_grpc_client::GrpcTlsConfig;
use smg_service_discovery::{
    ConsulDiscoveryConfig, DiscoveryConfig, DiscoveryConfigError, FileDiscoveryConfig,
    KubernetesDiscoveryConfig, ModelIdSource, Roles, SlurmDiscoveryConfig,
    DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
};

use super::DiscoverySettings;
use crate::service::controller::ConfigError;

const KEY_ENV: &str = "SMG_API_KEY";
const KEY_FILE_ENV: &str = "SMG_API_KEY_FILE";

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Provider {
    Kubernetes,
    File,
    Slurm,
    Consul,
}

/// The worker discovery flags, under the gateway's names.
/// The gateway's peer discovery and routing flags, `--router-selector` and `--model-alias`, stay there.
/// Three of the gateway's worker flags stand here too, for the workers a
/// discovery finds: how long a starting worker is waited for
/// ([`StartTiming`]).
#[derive(Clone, clap::Args)]
#[group(skip)]
pub(crate) struct DiscoveryFlags {
    /// Enable Kubernetes service discovery (the legacy spelling of
    /// `--discovery-provider kubernetes`)
    #[arg(
        long,
        default_value_t = false,
        help_heading = "Service Discovery (Kubernetes)"
    )]
    service_discovery: bool,

    /// Label selector for Kubernetes service discovery (format: key=value)
    #[arg(long, num_args = 1.., help_heading = "Service Discovery (Kubernetes)")]
    selector: Vec<String>,

    /// Port to use for discovered worker pods without a `smg.ai/worker-ports`
    /// annotation (pods running multiple servers list their ports there)
    #[arg(
        long,
        default_value_t = 80,
        help_heading = "Service Discovery (Kubernetes)"
    )]
    service_discovery_port: u16,

    /// Kubernetes namespace to watch for pods
    #[arg(long, help_heading = "Service Discovery (Kubernetes)")]
    service_discovery_namespace: Option<String>,

    /// Pod annotation containing the worker's KV connector name
    #[arg(
        long,
        default_value = "smg.ai/kv-connector",
        help_heading = "Service Discovery (Kubernetes)"
    )]
    kv_connector_annotation: String,

    /// Pod annotation containing per-worker KV engine IDs
    #[arg(
        long,
        default_value = "smg.ai/kv-engine-id",
        help_heading = "Service Discovery (Kubernetes)"
    )]
    kv_engine_id_annotation: String,

    /// Pod label containing the worker's prefill/decode pairing protocol
    #[arg(
        long,
        default_value = "smg.ai/pairing-protocol",
        help_heading = "Service Discovery (Kubernetes)"
    )]
    pairing_protocol_label: String,

    /// Label selector for encode server pods in EPD mode
    #[arg(long, num_args = 1.., help_heading = "Service Discovery (Kubernetes)")]
    encode_selector: Vec<String>,

    /// Label selector for prefill server pods in PD mode
    #[arg(long, num_args = 1.., help_heading = "Service Discovery (Kubernetes)")]
    prefill_selector: Vec<String>,

    /// Label selector for decode server pods in PD mode
    #[arg(long, num_args = 1.., help_heading = "Service Discovery (Kubernetes)")]
    decode_selector: Vec<String>,

    /// Override each worker's model_id from pod metadata.
    /// Accepted values: `namespace`, `label:<key>`, or `annotation:<key>`
    #[arg(long, help_heading = "Service Discovery (Kubernetes)", value_parser = parse_model_id_from)]
    model_id_from: Option<String>,

    /// Worker discovery provider. Give this or `--service-discovery`, not both
    #[arg(
        long,
        value_enum,
        conflicts_with = "service_discovery",
        help_heading = "Service Discovery"
    )]
    discovery_provider: Option<Provider>,

    /// Enable PD (Prefill-Decode) worker roles for worker discovery
    #[arg(
        long,
        default_value_t = false,
        conflicts_with = "epd_disaggregation",
        help_heading = "Service Discovery"
    )]
    pd_disaggregation: bool,

    /// Enable EPD (Encode-Prefill-Decode) worker roles for worker discovery
    #[arg(long, default_value_t = false, help_heading = "Service Discovery")]
    epd_disaggregation: bool,

    /// JSON manifest listing the workers, for `--discovery-provider file`. It
    /// may be created after startup
    #[arg(long, help_heading = "Service Discovery (File)")]
    discovery_file: Option<PathBuf>,

    /// Seconds between periodic discovery passes. Kubernetes, file and Consul
    /// discovery apply a change as it happens and use the pass to retry and
    /// to catch what went unreported; Slurm discovery polls at this interval
    /// (default: 30)
    #[arg(long, help_heading = "Service Discovery")]
    discovery_check_interval_secs: Option<u64>,

    /// Timeout in seconds for the startup and registration of a discovered
    /// worker, positive (default: 1800)
    #[arg(long, help_heading = "Service Discovery")]
    worker_startup_timeout_secs: Option<u64>,

    /// Grace period in seconds before the first startup check of a
    /// discovered worker, at most 31536000, one year (default: 0)
    #[arg(long, help_heading = "Service Discovery")]
    worker_startup_delay: Option<u64>,

    /// Interval in seconds between the startup checks of a discovered
    /// worker, positive and at most 31536000, one year (default: 30)
    #[arg(long, help_heading = "Service Discovery")]
    worker_startup_check_interval: Option<u64>,

    /// Slurm job name whose nodes are regular workers, for
    /// `--discovery-provider slurm` (can be specified multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_job_name: Vec<String>,

    /// Slurm job name whose nodes are encode workers (can be specified
    /// multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_encode_job_name: Vec<String>,

    /// Slurm job name whose nodes are prefill workers (can be specified
    /// multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_prefill_job_name: Vec<String>,

    /// Slurm job name whose nodes are decode workers (can be specified
    /// multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_decode_job_name: Vec<String>,

    /// Port of the inference server on every node of a discovered job
    /// (required with `--discovery-provider slurm`)
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_port: Option<u16>,

    /// Bootstrap port of the Slurm-discovered encode and prefill workers
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_bootstrap_port: Option<u16>,

    /// Discover this Slurm user's jobs, by name or uid (default: the user the
    /// controller runs as)
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_user: Option<String>,

    /// Discover only jobs charged to this Slurm account
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_account: Option<String>,

    /// Discover only jobs in this Slurm partition
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_partition: Option<String>,

    /// Consul service whose instances with passing health checks are the
    /// workers (required with `--discovery-provider consul`). Each instance's
    /// `smg_*` service metadata configures its worker
    #[arg(long, help_heading = "Service Discovery (Consul)")]
    consul_service: Option<String>,

    /// Consul's HTTP API address (default: `CONSUL_HTTP_ADDR`, else
    /// 127.0.0.1:8500; HTTPS for one with no scheme when `CONSUL_HTTP_SSL` is
    /// true). The ACL token and TLS settings come from
    /// Consul's environment variables: `CONSUL_HTTP_TOKEN` or
    /// `CONSUL_HTTP_TOKEN_FILE`, `CONSUL_CACERT`, `CONSUL_CLIENT_CERT` and
    /// `CONSUL_CLIENT_KEY`
    #[arg(long, help_heading = "Service Discovery (Consul)")]
    consul_address: Option<String>,

    /// Consul datacenter to read (default: the Consul agent's own)
    #[arg(long, help_heading = "Service Discovery (Consul)")]
    consul_datacenter: Option<String>,
    /// Key to send to discovered workers (env: SMG_API_KEY). The flag beats
    /// the environment, and a key together with a key file is refused
    #[arg(long, value_parser = StringValueParser::new().map(Credential), help_heading = "Service Discovery")]
    api_key: Option<Credential>,

    /// File holding the worker key alone, such as a mounted secret (env:
    /// SMG_API_KEY_FILE). Surrounding whitespace is dropped
    #[arg(long, help_heading = "Service Discovery")]
    api_key_file: Option<PathBuf>,

    /// Client certificate (PEM) presented to discovered HTTP workers for mTLS,
    /// and to discovered `grpcs://` workers when `--ca-cert-paths` is also set;
    /// with `--client-key-path`, both or neither
    #[arg(long, help_heading = "Service Discovery")]
    client_cert_path: Option<PathBuf>,

    /// Client private key (PEM) for mTLS with discovered workers; with
    /// `--client-cert-path`
    #[arg(long, help_heading = "Service Discovery")]
    client_key_path: Option<PathBuf>,

    /// CA certificates (PEM) discovered workers' TLS certificates are verified
    /// against (beside host roots for HTTP; sole trust roots turning on TLS for
    /// `grpcs://`); several paths per flag, and the flag repeats
    #[arg(long, num_args = 0.., help_heading = "Service Discovery")]
    ca_cert_paths: Vec<PathBuf>,
}

/// The key a discovered worker is called with.
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct Credential(String);

impl Credential {
    pub(super) fn value(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Credential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<redacted>")
    }
}

/// The client identity and the private CAs a discovered worker is dialed
/// with, as the files of the start held them.
#[derive(Clone, Default, Eq, PartialEq)]
pub(crate) struct ClientTls {
    /// The certificate and its key in one PEM, the certificate first.
    identity: Option<Vec<u8>>,
    /// The PEM of each CA file.
    ca_certificates: Vec<Vec<u8>>,
}

impl ClientTls {
    /// Whether the start gave neither an identity nor a CA.
    pub(super) fn is_empty(&self) -> bool {
        self.identity.is_none() && self.ca_certificates.is_empty()
    }

    pub(super) fn identity(&self) -> Option<&[u8]> {
        self.identity.as_deref()
    }

    pub(super) fn ca_certificates(&self) -> &[Vec<u8>] {
        &self.ca_certificates
    }

    /// The flag a client that does not build from these files is refused
    /// under: the certificate's, where an identity was given. A CA file is
    /// held to its kind ahead of that build, where it is read
    /// ([`read_ca`]).
    pub(super) fn flag(&self) -> &'static str {
        if self.identity.is_some() {
            "--client-cert-path"
        } else {
            "--ca-cert-paths"
        }
    }

    pub(super) fn grpc_tls(&self) -> Result<Option<GrpcTlsConfig>, ConfigError> {
        if self.ca_certificates.is_empty() {
            return Ok(None);
        }
        GrpcTlsConfig::from_pem(&self.ca_certificates, self.identity.as_deref())
            .map(Some)
            .map_err(|error| {
                let flag = if self.identity.is_some()
                    && GrpcTlsConfig::from_pem(&self.ca_certificates, None).is_ok()
                {
                    "--client-cert-path"
                } else {
                    "--ca-cert-paths"
                };
                refuse(flag, error.to_string())
            })
    }
}

/// The identity holds a private key, so no PEM prints: the text says what
/// was given.
impl fmt::Debug for ClientTls {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClientTls")
            .field("identity", &self.identity.is_some())
            .field("ca_certificates", &self.ca_certificates.len())
            .finish()
    }
}

/// The most seconds a start may state for the delay ahead of a found
/// worker's first probe, and for the pause between two probes: one year.
/// The workflow engine adds each to the instant it reads, and that sum
/// panics where it overflows.
const MAX_START_PAUSE_SECS: u64 = 365 * 24 * 60 * 60;

/// How long a registration waits for a found worker that is still
/// starting, in whole seconds: what the start's three timing flags state,
/// under a gateway's names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub(crate) struct StartTiming {
    /// How long a starting worker is polled before its registration fails:
    /// `--worker-startup-timeout-secs`.
    pub(super) timeout_secs: u64,
    /// How long a found worker is left alone ahead of its first probe:
    /// `--worker-startup-delay`.
    pub(super) delay_secs: u64,
    /// The pause between two probes of a starting worker:
    /// `--worker-startup-check-interval`.
    pub(super) check_interval_secs: u64,
}

/// A start that states none of the three: a gateway's defaults.
impl Default for StartTiming {
    fn default() -> Self {
        Self {
            timeout_secs: 1800,
            delay_secs: 0,
            check_interval_secs: 30,
        }
    }
}

impl fmt::Debug for DiscoveryFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DiscoveryFlags")
            .field("provider", &self.provider())
            .field("api_key", &self.api_key)
            .finish_non_exhaustive()
    }
}

impl DiscoveryFlags {
    fn provider(&self) -> Option<Provider> {
        if self.service_discovery {
            Some(Provider::Kubernetes)
        } else {
            self.discovery_provider
        }
    }

    /// The selected provider with its roles, its key, its client identity
    /// and its startup timing, or `None` where no flag selects one. The
    /// identity's files are read here, once. The key's two variables are
    /// read through `env`, and only for a selected provider: a variable
    /// left set for another program fails no start that has no use for it.
    pub(crate) fn configured(
        &self,
        env: impl Fn(&str) -> Option<OsString>,
    ) -> Result<Option<DiscoverySettings>, ConfigError> {
        let Some(settings) = self.settings()? else {
            return Ok(None);
        };
        let timing = self.start_timing()?;
        let credential = self.credential_with_env(env)?;
        let dial = self.client_tls()?;
        let found = DiscoverySettings::new(settings, self.roles(), credential)?;
        Ok(Some(found.dialing_with(dial).starting_by(timing)))
    }

    /// How long a found worker that is still starting is waited for: the
    /// three timing flags, each a gateway's default where it is absent
    /// ([`StartTiming::default`]). A timeout or a check interval of zero is
    /// refused under its flag, as a gateway's validator refuses each. A
    /// delay of zero dials a found worker at once.
    ///
    /// A delay or a check interval over one year is refused under its flag
    /// too ([`MAX_START_PAUSE_SECS`]). The workflow engine adds each to the
    /// instant it reads, and that sum panics where it overflows: at a value
    /// near the most a number holds. A gateway takes such a value under the
    /// same flag. The timeout keeps its range: no sum of the engine's own
    /// takes it, and a job's wait stops at the most a wait holds.
    fn start_timing(&self) -> Result<StartTiming, ConfigError> {
        let stock = StartTiming::default();
        let positive = |flag, stated: Option<u64>, stock| match stated {
            Some(0) => Err(refuse(flag, "must be positive")),
            stated => Ok(stated.unwrap_or(stock)),
        };
        let within_a_year = |flag, secs: u64| {
            if secs <= MAX_START_PAUSE_SECS {
                return Ok(secs);
            }
            let most = format!("must be at most {MAX_START_PAUSE_SECS} (one year)");
            Err(refuse(flag, most))
        };
        // Check flags in their own order: the first one stated wrongly is the one refused.
        let timeout_secs = positive(
            "--worker-startup-timeout-secs",
            self.worker_startup_timeout_secs,
            stock.timeout_secs,
        )?;
        let delay = self.worker_startup_delay.unwrap_or(stock.delay_secs);
        let delay_secs = within_a_year("--worker-startup-delay", delay)?;
        let interval = "--worker-startup-check-interval";
        let stated = positive(
            interval,
            self.worker_startup_check_interval,
            stock.check_interval_secs,
        )?;
        Ok(StartTiming {
            timeout_secs,
            delay_secs,
            check_interval_secs: within_a_year(interval, stated)?,
        })
    }

    /// The selected provider's settings, or `None` where no flag selects one.
    fn settings(&self) -> Result<Option<DiscoveryConfig>, ConfigError> {
        let provider = self.provider();
        self.validate_companions(provider)?;
        let selector = labels("--selector", &self.selector)?;
        let encode_selector = labels("--encode-selector", &self.encode_selector)?;
        let prefill_selector = labels("--prefill-selector", &self.prefill_selector)?;
        let decode_selector = labels("--decode-selector", &self.decode_selector)?;

        let interval = self
            .discovery_check_interval_secs
            .unwrap_or(DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS);
        if interval == 0 {
            return Err(refuse(
                "--discovery-check-interval-secs",
                "must be positive",
            ));
        }

        Ok(match provider {
            None => None,
            Some(Provider::Kubernetes) => {
                Some(DiscoveryConfig::Kubernetes(KubernetesDiscoveryConfig {
                    namespace: self.service_discovery_namespace.clone(),
                    port: self.service_discovery_port,
                    check_interval_secs: interval,
                    selector,
                    encode_selector,
                    prefill_selector,
                    decode_selector,
                    kv_connector_annotation: self.kv_connector_annotation.clone(),
                    kv_engine_id_annotation: self.kv_engine_id_annotation.clone(),
                    pairing_protocol_label: self.pairing_protocol_label.clone(),
                    model_id_source: self.model_id_from.clone(),
                    ..Default::default()
                }))
            }
            Some(Provider::File) => Some(DiscoveryConfig::File(FileDiscoveryConfig {
                path: self
                    .discovery_file
                    .as_ref()
                    .filter(|path| !path.as_os_str().is_empty())
                    .cloned()
                    .ok_or_else(|| refuse("--discovery-file", "give the manifest path"))?,
                check_interval_secs: interval,
            })),
            Some(Provider::Slurm) => {
                if !self.slurm_jobs().iter().any(|(_, names)| !names.is_empty()) {
                    return Err(refuse(
                        "--slurm-job-name",
                        "give at least one regular, encode, prefill or decode job name",
                    ));
                }
                Some(DiscoveryConfig::Slurm(SlurmDiscoveryConfig {
                    job_names: self.slurm_job_name.clone(),
                    encode_job_names: self.slurm_encode_job_name.clone(),
                    prefill_job_names: self.slurm_prefill_job_name.clone(),
                    decode_job_names: self.slurm_decode_job_name.clone(),
                    port: self
                        .slurm_port
                        .ok_or_else(|| refuse("--slurm-port", "give the worker port"))?,
                    bootstrap_port: self.slurm_bootstrap_port,
                    user: self.slurm_user.clone(),
                    account: self.slurm_account.clone(),
                    partition: self.slurm_partition.clone(),
                    check_interval_secs: interval,
                }))
            }
            Some(Provider::Consul) => Some(DiscoveryConfig::Consul(ConsulDiscoveryConfig {
                service: self
                    .consul_service
                    .as_ref()
                    .filter(|name| !name.is_empty())
                    .cloned()
                    .ok_or_else(|| refuse("--consul-service", "give the service name"))?,
                address: self.consul_address.clone(),
                datacenter: self.consul_datacenter.clone(),
                check_interval_secs: interval,
            })),
        })
    }

    fn slurm_jobs(&self) -> [(&'static str, &[String]); 4] {
        [
            ("--slurm-job-name", &self.slurm_job_name),
            ("--slurm-encode-job-name", &self.slurm_encode_job_name),
            ("--slurm-prefill-job-name", &self.slurm_prefill_job_name),
            ("--slurm-decode-job-name", &self.slurm_decode_job_name),
        ]
    }

    fn validate_companions(&self, provider: Option<Provider>) -> Result<(), ConfigError> {
        if provider != Some(Provider::File) && self.discovery_file.is_some() {
            return Err(refuse(
                "--discovery-file",
                "applies only to --discovery-provider file",
            ));
        }
        if provider != Some(Provider::Kubernetes) {
            const KUBERNETES: &str =
                "applies only to --discovery-provider kubernetes or --service-discovery";
            for (flag, given, role_selector) in [
                ("--selector", !self.selector.is_empty(), false),
                ("--encode-selector", !self.encode_selector.is_empty(), true),
                (
                    "--prefill-selector",
                    !self.prefill_selector.is_empty(),
                    true,
                ),
                ("--decode-selector", !self.decode_selector.is_empty(), true),
            ] {
                if given {
                    let reason = if role_selector {
                        format!(
                            "{KUBERNETES}; --pd-disaggregation or --epd-disaggregation selects the roles"
                        )
                    } else {
                        KUBERNETES.to_owned()
                    };
                    return Err(refuse(flag, reason));
                }
            }
        }
        if provider.is_none() {
            for (flag, given) in [
                ("--pd-disaggregation", self.pd_disaggregation),
                ("--epd-disaggregation", self.epd_disaggregation),
                (
                    "--discovery-check-interval-secs",
                    self.discovery_check_interval_secs.is_some(),
                ),
                (
                    "--worker-startup-timeout-secs",
                    self.worker_startup_timeout_secs.is_some(),
                ),
                (
                    "--worker-startup-delay",
                    self.worker_startup_delay.is_some(),
                ),
                (
                    "--worker-startup-check-interval",
                    self.worker_startup_check_interval.is_some(),
                ),
                ("--api-key", self.api_key.is_some()),
                ("--api-key-file", self.api_key_file.is_some()),
                ("--client-cert-path", self.client_cert_path.is_some()),
                ("--client-key-path", self.client_key_path.is_some()),
                ("--ca-cert-paths", !self.ca_cert_paths.is_empty()),
            ] {
                if given {
                    return Err(refuse(flag, "needs a discovery provider"));
                }
            }
        }
        if provider != Some(Provider::Slurm) {
            for (flag, given) in self
                .slurm_jobs()
                .map(|(flag, names)| (flag, !names.is_empty()))
                .into_iter()
                .chain([
                    ("--slurm-port", self.slurm_port.is_some()),
                    (
                        "--slurm-bootstrap-port",
                        self.slurm_bootstrap_port.is_some(),
                    ),
                    ("--slurm-user", self.slurm_user.is_some()),
                    ("--slurm-account", self.slurm_account.is_some()),
                    ("--slurm-partition", self.slurm_partition.is_some()),
                ])
            {
                if given {
                    return Err(refuse(flag, "applies only to --discovery-provider slurm"));
                }
            }
        }
        if provider != Some(Provider::Consul) {
            for (flag, given) in [
                ("--consul-service", self.consul_service.is_some()),
                ("--consul-address", self.consul_address.is_some()),
                ("--consul-datacenter", self.consul_datacenter.is_some()),
            ] {
                if given {
                    return Err(refuse(flag, "applies only to --discovery-provider consul"));
                }
            }
        }
        if provider == Some(Provider::Kubernetes) {
            if self.pd_disaggregation && !self.encode_selector.is_empty() {
                return Err(refuse(
                    "--encode-selector",
                    "applies to --epd-disaggregation, not --pd-disaggregation",
                ));
            }
            let roles = self.roles();
            if roles.is_none() && !self.encode_selector.is_empty() {
                return Err(refuse(
                    "--encode-selector",
                    "selects no roles alone; give --epd-disaggregation with --prefill-selector and --decode-selector",
                ));
            }
            if roles.is_some() && !self.selector.is_empty() {
                return Err(refuse(
                    "--selector",
                    "applies only to regular discovery; put shared labels on each role selector",
                ));
            }
        }
        Ok(())
    }

    /// The roles the provider registers.
    fn roles(&self) -> Option<Roles> {
        if self.epd_disaggregation {
            return Some(Roles::EncodePrefillDecode);
        }
        if self.pd_disaggregation {
            return Some(Roles::PrefillDecode);
        }
        let prefill_decode = [
            &self.prefill_selector,
            &self.decode_selector,
            &self.slurm_prefill_job_name,
            &self.slurm_decode_job_name,
        ]
        .into_iter()
        .any(|entries| !entries.is_empty());
        prefill_decode.then_some(
            if self.encode_selector.is_empty() && self.slurm_encode_job_name.is_empty() {
                Roles::PrefillDecode
            } else {
                Roles::EncodePrefillDecode
            },
        )
    }

    /// The credential the discovered workers are called with, if a flag or
    /// a variable read through `env` gives one.
    fn credential_with_env(
        &self,
        env: impl Fn(&str) -> Option<OsString>,
    ) -> Result<Option<Credential>, ConfigError> {
        let read_env = |name: &'static str, flag| {
            env(name)
                .map(|value| {
                    value.into_string().map_err(|_| {
                        refuse(flag, format!("{name} is set to a value that is not UTF-8"))
                    })
                })
                .transpose()
        };
        let key = match &self.api_key {
            Some(key) => Some(key.clone()),
            None => read_env(KEY_ENV, "--api-key")?.map(|key| Credential(key.trim().to_owned())),
        };
        let path = match &self.api_key_file {
            Some(path) => Some(path.clone()),
            None => read_env(KEY_FILE_ENV, "--api-key-file")?.map(PathBuf::from),
        };
        match (key, path) {
            (Some(_), Some(_)) => Err(refuse(
                "--api-key-file",
                format!("give one of --api-key ({KEY_ENV}) and --api-key-file ({KEY_FILE_ENV})"),
            )),
            (Some(key), None) if key.0.trim().is_empty() => {
                Err(refuse("--api-key", "the key is empty"))
            }
            (key, None) => Ok(key),
            (None, Some(path)) => read_key(&path).map(Some),
        }
    }

    /// The client identity and the CAs the discovered workers are dialed
    /// with, read from the files the flags name. A certificate and its key
    /// come together or not at all.
    fn client_tls(&self) -> Result<ClientTls, ConfigError> {
        let identity = match (&self.client_cert_path, &self.client_key_path) {
            (None, None) => None,
            (Some(cert), Some(key)) => {
                // One PEM, the certificate first, as the HTTP client takes
                // an identity: each part ends its line.
                let mut pem = read_pem("--client-cert-path", cert)?;
                if !pem.ends_with(b"\n") {
                    pem.push(b'\n');
                }
                pem.extend(read_pem("--client-key-path", key)?);
                if !pem.ends_with(b"\n") {
                    pem.push(b'\n');
                }
                Some(pem)
            }
            (Some(_), None) => {
                return Err(refuse(
                    "--client-key-path",
                    "give the key of the --client-cert-path certificate",
                ));
            }
            (None, Some(_)) => {
                return Err(refuse(
                    "--client-cert-path",
                    "give the certificate of the --client-key-path key",
                ));
            }
        };
        let ca_certificates = self
            .ca_cert_paths
            .iter()
            .map(|path| read_ca(path))
            .collect::<Result<_, _>>()?;
        Ok(ClientTls {
            identity,
            ca_certificates,
        })
    }
}

/// The bytes of a `--ca-cert-paths` file, held to their kind here, where
/// the path is known: the file holds a certificate, and each certificate
/// of it is one a root store takes. The HTTP client's build passes over a
/// file that holds none and adds no CA for it, and its refusal of a
/// certificate that does not read names no file.
fn read_ca(path: &Path) -> Result<Vec<u8>, ConfigError> {
    const FLAG: &str = "--ca-cert-paths";
    let pem = read_pem(FLAG, path)?;
    let bad_file = |reason: &str| refuse(FLAG, format!("{}: {reason}", path.display()));
    let mut roots = RootCertStore::empty();
    for certificate in CertificateDer::pem_slice_iter(&pem) {
        // The reader's error stays out of the text: it can quote a line of the file.
        certificate
            .ok()
            .and_then(|certificate| roots.add(certificate).ok())
            .ok_or_else(|| bad_file("a certificate of the file does not read"))?;
    }
    if roots.is_empty() {
        return Err(bad_file("the file holds no certificate"));
    }
    GrpcTlsConfig::from_pem(std::slice::from_ref(&pem), None).map_err(|error| {
        let detail = error.to_string();
        bad_file(detail.strip_prefix("CA bundle #0: ").unwrap_or(&detail))
    })?;
    Ok(pem)
}

/// The bytes of the file `path`, which `flag` names. One that cannot be
/// read and an empty one are refused under the flag, with the path. An
/// identity is held to its kind where the HTTP client is built, and a CA
/// file where it is read ([`read_ca`]).
fn read_pem(flag: &'static str, path: &Path) -> Result<Vec<u8>, ConfigError> {
    let bad_file = |reason: String| refuse(flag, format!("{}: {reason}", path.display()));
    let content = fs::read(path).map_err(|error| bad_file(error.to_string()))?;
    if content.iter().all(u8::is_ascii_whitespace) {
        return Err(bad_file("the file is empty".to_owned()));
    }
    Ok(content)
}

fn read_key(path: &Path) -> Result<Credential, ConfigError> {
    let bad_file = |reason| refuse("--api-key-file", format!("{}: {reason}", path.display()));
    let content = fs::read_to_string(path).map_err(|error| bad_file(error.to_string()))?;
    let value = content.trim();
    if value.is_empty() {
        return Err(bad_file("the file is empty".to_owned()));
    }
    if value.lines().count() > 1 {
        return Err(bad_file(
            "the file must hold the key alone on one line".to_owned(),
        ));
    }
    Ok(Credential(value.to_owned()))
}

fn labels(flag: &'static str, entries: &[String]) -> Result<HashMap<String, String>, ConfigError> {
    let mut labels = HashMap::new();
    let invalid = || refuse(flag, "expected 'key=value' selector entries");
    for entry in entries {
        let mut tokens = entry.split_whitespace().peekable();
        if tokens.peek().is_none() {
            return Err(invalid());
        }
        for token in tokens {
            let Some((key, value)) = token.split_once('=').filter(|(key, _)| !key.is_empty())
            else {
                return Err(invalid());
            };
            labels.insert(key.to_owned(), value.to_owned());
        }
    }
    Ok(labels)
}

fn parse_model_id_from(value: &str) -> Result<String, String> {
    ModelIdSource::parse(value)?;
    Ok(value.to_owned())
}

/// The refusal of settings the discovery crate refuses, under the flag
/// that sets the refused field. A refusal that names no field stands under
/// the provider's flag.
pub(super) fn refuse_settings(
    config: &DiscoveryConfig,
    roles: Roles,
    error: DiscoveryConfigError,
) -> ConfigError {
    const PROVIDER_FLAG: &str = "--discovery-provider";
    const ROLES: &str =
        "the roles follow --pd-disaggregation, --epd-disaggregation, or the prefill, decode and encode selectors and job names given";
    let DiscoveryConfigError::InvalidValue { field, .. } = &error else {
        let words = error.to_string();
        let reason = match config.validate(roles) {
            Err(check) if check.to_string() == words => format!("{words}; {ROLES}"),
            _ => words,
        };
        return refuse(PROVIDER_FLAG, reason);
    };
    let flag = match (config, field.as_str()) {
        (_, "discovery.check_interval_secs") => "--discovery-check-interval-secs",
        (DiscoveryConfig::Kubernetes(_), "discovery.port") => "--service-discovery-port",
        (DiscoveryConfig::Kubernetes(_), "discovery.kv_connector_annotation") => {
            "--kv-connector-annotation"
        }
        (DiscoveryConfig::Kubernetes(_), "discovery.kv_engine_id_annotation") => {
            "--kv-engine-id-annotation"
        }
        (DiscoveryConfig::Kubernetes(_), "discovery.pairing_protocol_label") => {
            "--pairing-protocol-label"
        }
        (DiscoveryConfig::Kubernetes(_), "discovery.model_id_source") => "--model-id-from",
        (DiscoveryConfig::File(_), "discovery.path") => "--discovery-file",
        (DiscoveryConfig::Slurm(_), "discovery.port") => "--slurm-port",
        (DiscoveryConfig::Slurm(_), "discovery.bootstrap_port") => "--slurm-bootstrap-port",
        (DiscoveryConfig::Slurm(_), "discovery.job_names") => "--slurm-job-name",
        (DiscoveryConfig::Slurm(_), "discovery.encode_job_names") => "--slurm-encode-job-name",
        (DiscoveryConfig::Slurm(_), "discovery.prefill_job_names") => "--slurm-prefill-job-name",
        (DiscoveryConfig::Slurm(_), "discovery.decode_job_names") => "--slurm-decode-job-name",
        (DiscoveryConfig::Slurm(_), "discovery.user") => "--slurm-user",
        (DiscoveryConfig::Slurm(_), "discovery.account") => "--slurm-account",
        (DiscoveryConfig::Slurm(_), "discovery.partition") => "--slurm-partition",
        (DiscoveryConfig::Consul(_), "discovery.service") => "--consul-service",
        (DiscoveryConfig::Consul(_), "discovery.address") => "--consul-address",
        (DiscoveryConfig::Consul(_), "discovery.datacenter") => "--consul-datacenter",
        _ => PROVIDER_FLAG,
    };
    refuse(flag, error.to_string())
}

pub(super) fn refuse(flag: &'static str, reason: impl Into<String>) -> ConfigError {
    ConfigError::DiscoveryFlag {
        flag,
        reason: reason.into(),
    }
}

#[cfg(test)]
#[path = "../../../../../tests/unit/service/controller/workers/discovery/flags/tests.rs"]
mod tests;
