//! One routing decision: the request and the ready workers a validated spec's first binding needs.
//!
//! The request names the binding's model, or a stand-in where there is no binding, and the
//! workers are the ones its plan places: one single worker, a prefill and decode pair, or that
//! pair and an encoder for a request with one image. The prefill, the decode and the encoder
//! share one pairing class and all take images, so they can be placed together.
//!
//! The decision is shallow on purpose. The workers are idle, and the request states no tenant,
//! header or session key and a prompt of 16 tokens, so its priority is the spec's default. A
//! first binding whose matcher asks more of a request than that does not match it: a later
//! binding decides the request, or the engine sheds it.

use smg_grand_central::{
    document::{PlanName, PolicySpec},
    engine::{
        Candidate, Constraints, Decision, EncodeItems, EncodePlaced, EncodePool, EncoderFacts,
        Engine, Identity, PairPools, Phase, PoolFacts, RequestFacts, Role, Scratch, WorkerId,
    },
    store::EncodeHandoff,
};

/// The decision `engine` makes for `spec`'s first binding. `placed` holds the encoders an `epd`
/// plan placed, and stays empty under any other plan.
pub(crate) fn decide_once(
    spec: &PolicySpec,
    engine: &Engine,
    placed: &mut EncodePlaced,
) -> Decision {
    let (model, plan) = spec
        .bindings
        .first()
        .map_or(("fuzz-model", PlanName::Single), |binding| {
            // A prefix or suffix matches its literal part as a model id.
            let model = binding.matcher.model.trim_matches('*');
            let model = if model.is_empty() {
                "fuzz-model"
            } else {
                model
            };
            (model, binding.plan.unwrap_or_default())
        });
    let mut facts = RequestFacts::default();
    facts.model = model;
    facts.seed = 7;
    facts.now_micros = 1_000_000;
    facts.prompt_tokens = 16;
    let mut pool = PoolFacts::default();
    pool.pool_size = 1;
    pool.generation = engine.generation();
    let constraints = Constraints::default();
    let mut scratch = Scratch::new();

    if !matches!(plan, PlanName::PdPair | PlanName::Epd) {
        let candidate = Candidate::ready(0, WorkerId(1), Role::Single);
        return engine.decide(&facts, &pool, &[candidate], &constraints, &mut scratch);
    }

    facts.phase = Phase::Prefill;
    let mut prefill = Candidate::ready(0, WorkerId(2), Role::Prefill);
    prefill.pair_class = 1;
    prefill.vision = true;
    let mut decode = Candidate::ready(0, WorkerId(3), Role::Decode);
    decode.pair_class = 1;
    decode.vision = true;
    let pools = PairPools::of(
        std::slice::from_ref(&prefill),
        std::slice::from_ref(&decode),
    );
    if plan == PlanName::PdPair {
        return engine.decide_pair(
            &facts,
            &pool,
            pools,
            &constraints,
            &constraints,
            &mut scratch,
        );
    }

    facts.media.images = 1;
    let mut encoder = Candidate::ready(0, WorkerId(4), Role::Encode);
    encoder.vision = true;
    let mut encoder_facts = EncoderFacts::default();
    encoder_facts.class = 1;
    encoder_facts.handoff = EncodeHandoff::Push;
    let mut encode = EncodePool::default();
    encode.encoders = std::slice::from_ref(&encoder);
    encode.facts = std::slice::from_ref(&encoder_facts);
    encode.prefill_classes = &[1];
    let keys = [Identity::hashed(11)];
    let mut items = EncodeItems::default();
    items.keys = &keys;
    engine.decide_encode_pair(
        &facts,
        &pool,
        pools,
        encode,
        items,
        &constraints,
        &constraints,
        &constraints,
        &mut scratch,
        placed,
    )
}
