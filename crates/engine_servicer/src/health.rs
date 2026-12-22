use std::{pin::Pin, sync::Arc, time::Duration};

use futures::Stream;
use smg_grpc_client::INSTANCE_ID_METADATA_KEY;
use tonic::{metadata, Request, Response, Status};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_server::Health, HealthCheckRequest,
    HealthCheckResponse,
};

const HEALTH_WATCH_INTERVAL: Duration = Duration::from_millis(250);

type HealthWatchStream = Pin<Box<dyn Stream<Item = Result<HealthCheckResponse, Status>> + Send>>;

#[derive(Clone)]
pub(crate) struct HealthReporter {
    services: Vec<String>,
    serving: Arc<dyn Fn() -> bool + Send + Sync>,
    instance_id: metadata::MetadataValue<metadata::Ascii>,
}

impl HealthReporter {
    /// `services` are the names answered (the empty name is the whole server);
    /// `serving` is evaluated per probe.
    pub(crate) fn new(services: &[&str], serving: Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        use std::{collections::hash_map::RandomState, hash::BuildHasher};
        let id = format!("{:016x}", RandomState::new().hash_one(0u64))
            .parse()
            .unwrap_or_else(|_| metadata::MetadataValue::from_static("0"));
        Self {
            services: services.iter().map(|s| s.to_string()).collect(),
            serving,
            instance_id: id,
        }
    }

    fn status(&self, service: &str) -> Result<ServingStatus, Status> {
        if !self.services.iter().any(|s| s == service) {
            return Err(Status::not_found(format!("unknown service {service:?}")));
        }
        Ok(if (self.serving)() {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        })
    }
}

#[tonic::async_trait]
impl Health for HealthReporter {
    type WatchStream = HealthWatchStream;

    async fn check(
        &self,
        request: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        let status = self.status(&request.into_inner().service)?;
        let mut res = Response::new(HealthCheckResponse {
            status: status as i32,
        });
        res.metadata_mut()
            .insert(INSTANCE_ID_METADATA_KEY, self.instance_id.clone());
        Ok(res)
    }

    async fn watch(
        &self,
        request: Request<HealthCheckRequest>,
    ) -> Result<Response<Self::WatchStream>, Status> {
        let service = request.into_inner().service;
        let stream = futures::stream::unfold(
            (self.clone(), service, None),
            |(reporter, service, last)| async move {
                loop {
                    let status = match reporter.status(&service) {
                        Ok(status) => status as i32,
                        Err(status) => return Some((Err(status), (reporter, service, last))),
                    };
                    if last != Some(status) {
                        return Some((
                            Ok(HealthCheckResponse { status }),
                            (reporter, service, Some(status)),
                        ));
                    }
                    tokio::time::sleep(HEALTH_WATCH_INTERVAL).await;
                }
            },
        );
        Ok(Response::new(Box::pin(stream)))
    }
}
