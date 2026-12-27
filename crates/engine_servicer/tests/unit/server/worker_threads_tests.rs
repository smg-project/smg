use super::{parse_worker_threads, DEFAULT_WORKER_THREADS};

#[test]
fn one_worker_by_default() {
    assert_eq!(parse_worker_threads(None), 1);
}

#[test]
fn worker_threads_default_and_override() {
    assert_eq!(parse_worker_threads(None), DEFAULT_WORKER_THREADS);
    assert_eq!(parse_worker_threads(Some(" 8 ")), 8);
    assert_eq!(parse_worker_threads(Some("0")), DEFAULT_WORKER_THREADS);
    assert_eq!(parse_worker_threads(Some("many")), DEFAULT_WORKER_THREADS);
}
