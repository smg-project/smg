/// The request being routed.
#[derive(Debug, Clone, Copy)]
pub struct RequestInputs<'a> {
    pub prompt_tokens: usize,
    pub block_size: usize,
    /// Prompt length in blocks, at least 1 (an empty prompt still costs one block of accounting).
    pub request_blocks: usize,
    pub avg_load: f64,
    /// Chain hash of the prompt's blocks, position `i` covering blocks `0..=i`, when the host
    /// computed them.
    pub prefix_hashes: Option<&'a [u64]>,
}

/// One eligible worker as the policy sees it.
#[derive(Debug, Clone)]
pub struct CandidateInputs<'a> {
    /// Position in the host's worker slice; a picker names a candidate by its position in
    /// `candidates`, never by this.
    pub idx: usize,
    pub url: &'a str,
    pub device_blocks: f64,
    pub effective_score: f64,
}

impl CandidateInputs<'_> {
    /// Prompt tokens this worker would still have to prefill after the prefix it holds.
    pub fn uncached_prompt_tokens(&self, request: &RequestInputs<'_>) -> usize {
        let cached = (self.device_blocks.max(0.0) * request.block_size as f64) as usize;
        request.prompt_tokens.saturating_sub(cached)
    }
}
