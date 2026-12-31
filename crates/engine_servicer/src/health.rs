use std::{
    collections::hash_map::RandomState, hash::BuildHasher, pin::Pin, sync::Arc, time::Duration,
};

use futures::{stream, Stream, StreamExt};
use smg_grpc_client::INSTANCE_ID_METADATA_KEY;
use tonic::{metadata::AsciiMetadataValue, Request, Response, Status};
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
    instance_id: Option<AsciiMetadataValue>,
}

impl HealthReporter {
    /// `services` are the names answered (the empty name is the whole server);
    /// `serving` is evaluated per probe.
    pub(crate) fn new(services: &[&str], serving: Arc<dyn Fn() -> bool + Send + Sync>) -> Self {
        let hash = RandomState::new();
        let id = format!("{:016x}{:016x}", hash.hash_one(0u64), hash.hash_one(1u64));
        Self {
            services: services.iter().map(|s| s.to_string()).collect(),
            serving,
            instance_id: AsciiMetadataValue::try_from(id).ok(),
        }
    }

    fn is_known(&self, service: &str) -> bool {
        self.services.iter().any(|s| s == service)
    }

    fn serving_status(serving: &(dyn Fn() -> bool + Send + Sync)) -> ServingStatus {
        if serving() {
            ServingStatus::Serving
        } else {
            ServingStatus::NotServing
        }
    }

    fn attach_instance_id<T>(&self, response: &mut Response<T>) {
        if let Some(instance_id) = &self.instance_id {
            response
                .metadata_mut()
                .insert(INSTANCE_ID_METADATA_KEY, instance_id.clone());
        }
    }
}

#[tonic::async_trait]
impl Health for HealthReporter {
    type WatchStream = HealthWatchStream;

    async fn check(
        &self,
        request: Request<HealthCheckRequest>,
    ) -> Result<Response<HealthCheckResponse>, Status> {
        let service = request.into_inner().service;
        if !self.is_known(&service) {
            return Err(Status::not_found(format!("unknown service {service:?}")));
        }
        let mut response = Response::new(HealthCheckResponse {
            status: Self::serving_status(&*self.serving) as i32,
        });
        self.attach_instance_id(&mut response);
        Ok(response)
    }

    async fn watch(
        &self,
        request: Request<HealthCheckRequest>,
    ) -> Result<Response<Self::WatchStream>, Status> {
        let service = request.into_inner().service;
        let stream: Self::WatchStream = if self.is_known(&service) {
            let serving = Arc::clone(&self.serving);
            Box::pin(stream::unfold(
                (serving, None),
                |(serving, last)| async move {
                    loop {
                        let status = Self::serving_status(&*serving) as i32;
                        if last != Some(status) {
                            return Some((
                                Ok(HealthCheckResponse { status }),
                                (serving, Some(status)),
                            ));
                        }
                        tokio::time::sleep(HEALTH_WATCH_INTERVAL).await;
                    }
                },
            ))
        } else {
            // `grpc.health.v1` Watch reports SERVICE_UNKNOWN without ending the call; `services`
            // is fixed at construction, so no status change can follow.
            Box::pin(
                stream::once(std::future::ready(Ok(HealthCheckResponse {
                    status: ServingStatus::ServiceUnknown as i32,
                })))
                .chain(stream::pending()),
            )
        };
        let mut response = Response::new(stream);
        self.attach_instance_id(&mut response);
        Ok(response)
    }
}

#[cfg(test)]
#[path = "../tests/unit/health/tests.rs"]
mod tests;
