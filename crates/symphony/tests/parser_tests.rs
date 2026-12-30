#[expect(
    dead_code,
    reason = "the integration tests share these helpers, and these ask nothing of the fixture tree"
)]
mod common;

mod parser;
