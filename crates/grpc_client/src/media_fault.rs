use tonic::{metadata::MetadataValue, Status};

/// A router reading this trailer answers 400 for the request's fault, 502 for its host's, and
/// records no circuit-breaker sample against the worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerMediaFault {
    Client,
    Transient,
}

impl WorkerMediaFault {
    pub const METADATA_KEY: &'static str = "smg-media-fault";

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Client => "client",
            Self::Transient => "transient",
        }
    }

    pub fn stamp(self, mut status: Status) -> Status {
        status.metadata_mut().insert(
            Self::METADATA_KEY,
            MetadataValue::from_static(self.as_str()),
        );
        status
    }

    pub fn from_status(status: &Status) -> Option<Self> {
        match status.metadata().get(Self::METADATA_KEY)?.to_str().ok()? {
            "client" => Some(Self::Client),
            "transient" => Some(Self::Transient),
            _ => None,
        }
    }
}

/// A router that reads no code (older worker, unknown code) answers `media_fetch_failed`.
pub const MEDIA_CODE_METADATA_KEY: &str = "smg-media-code";

pub fn stamp_media_code(mut status: Status, code: &'static str) -> Status {
    status
        .metadata_mut()
        .insert(MEDIA_CODE_METADATA_KEY, MetadataValue::from_static(code));
    status
}

pub fn media_code(status: &Status) -> Option<&str> {
    status
        .metadata()
        .get(MEDIA_CODE_METADATA_KEY)?
        .to_str()
        .ok()
}

#[cfg(test)]
mod tests {
    use tonic::Code;

    use super::*;

    #[test]
    fn a_report_survives_the_status_it_is_stamped_on() {
        for fault in [WorkerMediaFault::Client, WorkerMediaFault::Transient] {
            let status = fault.stamp(Status::unavailable("media fetch timed out after 10s"));
            assert_eq!(status.code(), Code::Unavailable);
            assert_eq!(status.message(), "media fetch timed out after 10s");
            assert_eq!(WorkerMediaFault::from_status(&status), Some(fault));
        }
    }

    #[test]
    fn a_code_survives_the_status_it_is_stamped_on() {
        let status = stamp_media_code(
            WorkerMediaFault::Client.stamp(Status::invalid_argument("over the cap")),
            "media_too_large",
        );
        assert_eq!(status.code(), Code::InvalidArgument);
        assert_eq!(media_code(&status), Some("media_too_large"));
        assert_eq!(
            WorkerMediaFault::from_status(&status),
            Some(WorkerMediaFault::Client)
        );
        assert_eq!(media_code(&Status::invalid_argument("plain")), None);
    }

    #[test]
    fn a_status_without_the_report_carries_none() {
        assert_eq!(
            WorkerMediaFault::from_status(&Status::unavailable("engine unavailable")),
            None
        );
        let mut odd = Status::unavailable("odd");
        odd.metadata_mut().insert(
            WorkerMediaFault::METADATA_KEY,
            MetadataValue::from_static("elsewhere"),
        );
        assert_eq!(WorkerMediaFault::from_status(&odd), None);
    }
}
