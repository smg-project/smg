use opentelemetry_sdk::trace::{InMemorySpanExporter, Sampler};

use super::*;

mod timing_guards;

impl Trace {
    pub(in crate::vllm) fn capture(slot: &OnceLock<Self>) -> InMemorySpanExporter {
        let exporter = InMemorySpanExporter::default();
        let provider = SdkTracerProvider::builder()
            .with_sampler(Sampler::ParentBased(Box::new(Sampler::AlwaysOn)))
            .with_simple_exporter(exporter.clone())
            .build();
        let tracer = provider.tracer("test");
        assert!(slot.set(Self { provider, tracer }).is_ok());
        exporter
    }
}

#[test]
fn engine_durations_use_only_the_timestamps_they_need() {
    let mut timing = VllmEngineTiming {
        queued: Some(1.0),
        scheduled: Some(3.0),
        first_token: Some(7.0),
        last_token: Some(7.0),
    };
    assert_eq!(durations(&timing), [2.0, 4.0, 0.0, 4.0].map(Some));
    timing.last_token = Some(10.0);
    assert_eq!(durations(&timing), [2.0, 4.0, 3.0, 7.0].map(Some));
    timing.first_token = None;
    assert_eq!(durations(&timing), [Some(2.0), None, None, Some(7.0)]);
}
