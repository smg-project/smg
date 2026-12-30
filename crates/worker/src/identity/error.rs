use super::endpoint::Endpoint;

/// Worker-related errors. An arm that names a worker writes its address
/// redacted ([`Endpoint::redacted_url`]: the credentials masked, a query
/// or fragment dropped, a plain address byte for byte, an unparsable one
/// replaced by a marker): the message follows a redacted field into log
/// lines, step failures and response bodies, and must not repeat the
/// address raw. The `url` field keeps the registered address for the code
/// that matches on it.
#[derive(Debug, thiserror::Error)]
pub enum WorkerError {
    #[error("Health check failed for worker {}: {reason}", shown(.url))]
    HealthCheckFailed { url: String, reason: String },

    #[error("Worker not found: {}", shown(.url))]
    WorkerNotFound { url: String },

    #[error("Invalid worker configuration: {message}")]
    InvalidConfiguration { message: String },

    /// An HTTP transport error, or a gRPC dial failure or fronted-back connection loss. The
    /// gateway charges only the gRPC ones, and starts transport cooldown for a regular worker.
    #[error("Network error for worker {}: {error}", shown(.url))]
    NetworkError { url: String, error: String },

    /// A gRPC health-ask no-answer without connection loss (charged without cooldown), or an
    /// uncharged ZMQ/HTTP setup error (no connector, unfinished handshake, client build).
    #[error("Connection failed for worker {}: {reason}", shown(.url))]
    ConnectionFailed { url: String, reason: String },

    /// Refused by this process (pre-dial, stale TLS/send policy, or non-gateway); never charged.
    #[error("Connection failed for worker {}: {reason}", shown(.url))]
    ConnectRefused { url: String, reason: String },

    #[error("{operation} failed for worker {}: {reason}", shown(.url))]
    OperationFailed {
        url: String,
        operation: String,
        reason: String,
    },
}

fn shown(url: &str) -> String {
    if url.is_empty() {
        String::new()
    } else {
        Endpoint::redacted_url(url)
    }
}

fn shown_unranked(url: &str) -> String {
    if url.is_empty() {
        String::new()
    } else {
        Endpoint::redacted_url_unranked(url)
    }
}

impl WorkerError {
    /// Refused by this process (pre-dial, stale TLS/send policy, or non-gateway); never charged.
    pub fn refused_connect(url: impl Into<String>, reason: impl Into<String>) -> Self {
        Self::ConnectRefused {
            url: url.into(),
            reason: reason.into(),
        }
    }

    /// Formats this error with `redacted_url` when `url` matches `raw_url` (avoiding
    /// `Display`'s rank-reading mask on unranked `user@<digits>` addresses) and masks
    /// routed HTTP request URLs as unranked.
    pub(crate) fn display_redacted(&self, raw_url: &str, redacted_url: &str) -> String {
        let mask = |url: &str| {
            if url == raw_url {
                redacted_url.to_string()
            } else {
                shown_unranked(url)
            }
        };
        match self {
            Self::HealthCheckFailed { url, reason } => {
                format!("Health check failed for worker {}: {reason}", mask(url))
            }
            Self::WorkerNotFound { url } => format!("Worker not found: {}", mask(url)),
            Self::InvalidConfiguration { .. } => self.to_string(),
            Self::NetworkError { url, error } => {
                format!("Network error for worker {}: {error}", mask(url))
            }
            Self::ConnectionFailed { url, reason } | Self::ConnectRefused { url, reason } => {
                format!("Connection failed for worker {}: {reason}", mask(url))
            }
            Self::OperationFailed {
                url,
                operation,
                reason,
            } => format!("{operation} failed for worker {}: {reason}", mask(url)),
        }
    }
}

/// Result type for worker operations.
pub type WorkerResult<T> = Result<T, WorkerError>;

/// The client's text would repeat the request URL, so the URL moves to `url` and the text goes
/// without it.
impl From<reqwest::Error> for WorkerError {
    fn from(err: reqwest::Error) -> Self {
        let url = err.url().map(|u| u.to_string()).unwrap_or_default();
        WorkerError::NetworkError {
            url,
            error: err.without_url().to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use super::*;
    use crate::{connection::http_client::LazyHttpClient, test_support::RefusedAddress};

    #[tokio::test]
    async fn a_client_error_converts_without_the_clients_url() {
        let refused = RefusedAddress::reserve();
        let addr = refused.addr();
        let url = format!("http://{addr}/health?token=s3cret");
        let error: WorkerError = LazyHttpClient::deferred()
            .client()
            .get(&url)
            .send()
            .await
            .expect_err("nothing listens at the address")
            .into();
        let text = error.to_string();
        assert!(!text.contains("s3cret"), "{text}");
        assert_eq!(text.matches(&addr.to_string()).count(), 1, "{text}");
    }

    #[test]
    fn test_health_check_failed_display() {
        let error = WorkerError::HealthCheckFailed {
            url: "http://worker1:8080".to_string(),
            reason: "Connection refused".to_string(),
        };
        assert_eq!(
            error.to_string(),
            "Health check failed for worker http://worker1:8080: Connection refused"
        );
    }

    #[test]
    fn test_worker_not_found_display() {
        let error = WorkerError::WorkerNotFound {
            url: "http://worker2:8080".to_string(),
        };
        assert_eq!(error.to_string(), "Worker not found: http://worker2:8080");
    }

    #[test]
    fn test_invalid_configuration_display() {
        let error = WorkerError::InvalidConfiguration {
            message: "Missing port number".to_string(),
        };
        assert_eq!(
            error.to_string(),
            "Invalid worker configuration: Missing port number"
        );
    }

    #[test]
    fn test_network_error_display() {
        let error = WorkerError::NetworkError {
            url: "http://worker3:8080".to_string(),
            error: "Timeout after 30s".to_string(),
        };
        assert_eq!(
            error.to_string(),
            "Network error for worker http://worker3:8080: Timeout after 30s"
        );
    }

    #[test]
    fn test_worker_error_implements_std_error() {
        let error = WorkerError::WorkerNotFound {
            url: "http://test".to_string(),
        };
        let _: &dyn Error = &error;
        assert!(error.source().is_none());
    }

    #[test]
    fn test_error_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<WorkerError>();
    }

    #[test]
    fn test_worker_result_type_alias() {
        let result: WorkerResult<i32> = Ok(42);
        assert!(matches!(result, Ok(42)));

        let error = WorkerError::WorkerNotFound {
            url: "test".to_string(),
        };
        let result: WorkerResult<i32> = Err(error);
        assert!(result.is_err());
    }

    #[test]
    fn test_empty_url_handling() {
        let error1 = WorkerError::HealthCheckFailed {
            url: String::new(),
            reason: "No connection".to_string(),
        };
        assert_eq!(
            error1.to_string(),
            "Health check failed for worker : No connection"
        );

        let error2 = WorkerError::NetworkError {
            url: String::new(),
            error: "DNS failure".to_string(),
        };
        assert_eq!(error2.to_string(), "Network error for worker : DNS failure");

        let error3 = WorkerError::WorkerNotFound { url: String::new() };
        assert_eq!(error3.to_string(), "Worker not found: ");
    }

    #[test]
    fn test_special_characters_in_messages() {
        let error = WorkerError::InvalidConfiguration {
            message: "Invalid JSON: {\"error\": \"test\"}".to_string(),
        };
        assert_eq!(
            error.to_string(),
            "Invalid worker configuration: Invalid JSON: {\"error\": \"test\"}"
        );

        let error2 = WorkerError::HealthCheckFailed {
            url: "http://测试:8080".to_string(),
            reason: "连接被拒绝".to_string(),
        };
        assert_eq!(
            error2.to_string(),
            "Health check failed for worker http://测试:8080: 连接被拒绝"
        );
    }

    #[test]
    fn test_very_long_error_messages() {
        let long_message = "A".repeat(10000);
        let error = WorkerError::InvalidConfiguration {
            message: long_message.clone(),
        };
        let display = error.to_string();
        assert!(display.contains(&long_message));
        assert_eq!(
            display.len(),
            "Invalid worker configuration: ".len() + long_message.len()
        );
    }

    #[test]
    fn test_reqwest_error_conversion() {
        let network_error = WorkerError::NetworkError {
            url: "http://example.com".to_string(),
            error: "connection timeout".to_string(),
        };

        match network_error {
            WorkerError::NetworkError { url, error } => {
                assert_eq!(url, "http://example.com");
                assert_eq!(error, "connection timeout");
            }
            _ => panic!("Expected NetworkError variant"),
        }
    }

    #[test]
    fn a_credentialed_address_is_masked_in_every_arm_that_names_one() {
        let url = "http://user:secret@worker:3000".to_string();
        let errors = [
            WorkerError::HealthCheckFailed {
                url: url.clone(),
                reason: "health probe returned non-success".to_string(),
            },
            WorkerError::WorkerNotFound { url: url.clone() },
            WorkerError::NetworkError {
                url: url.clone(),
                error: "timeout".to_string(),
            },
            WorkerError::ConnectionFailed {
                url: url.clone(),
                reason: "refused".to_string(),
            },
            WorkerError::ConnectRefused {
                url: url.clone(),
                reason: "not dialed".to_string(),
            },
            WorkerError::OperationFailed {
                url: url.clone(),
                operation: "Flush cache".to_string(),
                reason: "500".to_string(),
            },
        ];
        for error in &errors {
            let line = error.to_string();
            assert!(
                !line.contains("secret") && line.contains("http://***@worker:3000"),
                "{line}"
            );
        }
        assert!(
            matches!(&errors[1], WorkerError::WorkerNotFound { url } if url.contains("secret"))
        );
        let error = WorkerError::ConnectionFailed {
            url: "http://worker:3000/v1?token=secret".to_string(),
            reason: "refused".to_string(),
        };
        assert_eq!(
            error.to_string(),
            "Connection failed for worker http://worker:3000/v1: refused"
        );
    }

    #[test]
    fn display_redacted_matches_display_and_masks_unranked_addresses() {
        let plain = "http://worker:3000";
        let plain_errors = [
            WorkerError::HealthCheckFailed {
                url: plain.to_string(),
                reason: "probe failed".to_string(),
            },
            WorkerError::WorkerNotFound {
                url: plain.to_string(),
            },
            WorkerError::NetworkError {
                url: plain.to_string(),
                error: "timeout".to_string(),
            },
            WorkerError::ConnectionFailed {
                url: plain.to_string(),
                reason: "refused".to_string(),
            },
            WorkerError::ConnectRefused {
                url: plain.to_string(),
                reason: "not dialed".to_string(),
            },
            WorkerError::OperationFailed {
                url: plain.to_string(),
                operation: "start_profile".to_string(),
                reason: "HTTP 500".to_string(),
            },
            WorkerError::InvalidConfiguration {
                message: "bad config".to_string(),
            },
        ];
        for error in &plain_errors {
            assert_eq!(error.display_redacted(plain, plain), error.to_string());
            assert_eq!(
                error.display_redacted("http://other:1", "http://masked:1"),
                error.to_string()
            );
        }

        let digit = "grpc://pebble@2130706433";
        let masked_digit = "grpc://***@2130706433";
        let digit_errors = [
            WorkerError::HealthCheckFailed {
                url: digit.to_string(),
                reason: "probe failed".to_string(),
            },
            WorkerError::WorkerNotFound {
                url: digit.to_string(),
            },
            WorkerError::NetworkError {
                url: digit.to_string(),
                error: "timeout".to_string(),
            },
            WorkerError::ConnectionFailed {
                url: digit.to_string(),
                reason: "refused".to_string(),
            },
            WorkerError::ConnectRefused {
                url: digit.to_string(),
                reason: "not dialed".to_string(),
            },
            WorkerError::OperationFailed {
                url: digit.to_string(),
                operation: "start_profile".to_string(),
                reason: "unavailable".to_string(),
            },
        ];
        for error in &digit_errors {
            let line = error.display_redacted(digit, masked_digit);
            assert!(
                !line.contains("pebble") && line.contains(masked_digit),
                "{line}"
            );
        }

        let ranked = "grpc://user@worker:8000@1";
        let masked_ranked = "grpc://***@worker:8000@1";
        let ranked_err = WorkerError::ConnectionFailed {
            url: ranked.to_string(),
            reason: "refused".to_string(),
        };
        assert_eq!(
            ranked_err.display_redacted(ranked, masked_ranked),
            "Connection failed for worker grpc://***@worker:8000@1: refused"
        );
        assert_eq!(
            ranked_err.display_redacted("grpc://other:8000@0", "grpc://other:8000@0"),
            "Connection failed for worker grpc://***@1: refused"
        );

        let routed = WorkerError::OperationFailed {
            url: "http://user:secret@worker:3000/start_profile?token=@1234".to_string(),
            operation: "start_profile".to_string(),
            reason: "HTTP 500".to_string(),
        };
        let line = routed.display_redacted(
            "http://user:secret@worker:3000?token=@1234#local",
            "http://***@worker:3000",
        );
        assert_eq!(
            line,
            "start_profile failed for worker http://***@worker:3000/start_profile: HTTP 500"
        );
    }

    #[test]
    fn test_error_equality() {
        let error1 = WorkerError::WorkerNotFound {
            url: "http://test".to_string(),
        };
        let error2 = WorkerError::WorkerNotFound {
            url: "http://test".to_string(),
        };
        assert_eq!(error1.to_string(), error2.to_string());
    }
}
