//! A program that decides in its own process: the engine chooses the worker each request goes to,
//! inside the program that serves the request. Run: `cargo run -p smg-grand-central --features
//! in-process --example in_process`.

#![expect(
    clippy::print_stdout,
    reason = "an example says on its output what it did"
)]

use std::{error::Error, sync::Arc};

use engine_load::{decided_by_engine_load, stages};
use http::{HeaderMap, HeaderValue};
use program::{encode_settings, pair_settings, settings, Asked, Plan, Program, OWN_ANSWER};
use smg_grand_central::{
    document::{AppliedSpec, DecodePick, PolicySettings, PolicySpec},
    engine::{
        Candidate, Constraints, Identity, PoolFacts, RequestFacts, Role, Scratch, Target, WorkerId,
    },
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig, WorkerStatus, WorkerType},
};

mod engine_load;
mod program;
mod ring;

const MODEL: &str = "model-a";

const FAILING: &str = "http://worker-1:8000";

const ANSWERING: &str = "http://worker-6:8000";

fn dialed(address: &str, kind: WorkerType, transport: ConnectionMode) -> Arc<dyn Worker> {
    let health = HealthCheckConfig {
        disable_health_check: true,
        ..HealthCheckConfig::default()
    };
    let worker = <BasicWorkerBuilder>::new(address)
        .model(ModelCard::new(MODEL))
        .worker_type(kind)
        .connection_mode(transport)
        .health_config(health)
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn worker(address: &str, kind: WorkerType) -> Arc<dyn Worker> {
    dialed(address, kind, ConnectionMode::Http)
}

fn send(worker: &dyn Worker) -> u16 {
    let status = match worker.url() {
        FAILING => 502,
        ANSWERING => OWN_ANSWER,
        _ => 200,
    };
    println!("  sent to {}, answered {status}", worker.url());
    status
}

fn own_stage() -> Result<(), Box<dyn Error>> {
    let mut document = PolicySpec::preset("round_robin")?;
    decided_by_engine_load(&mut document);
    let engine = document.validate_in(&stages()?, &[])?;
    let rank = |position: u32, dp_rank: u16, in_flight: u32| {
        let mut row = Candidate::ready(position, WorkerId(u64::from(position)), Role::Single);
        row.engine = 0;
        row.dp_rank = dp_rank;
        row.dp_size = 2;
        row.in_flight = in_flight;
        row
    };
    let mut alone = Candidate::ready(2, WorkerId(2), Role::Single);
    alone.engine = 1;
    alone.in_flight = 2;
    let records = [rank(0, 0, 3), rank(1, 1, 0), alone];
    let mut facts = RequestFacts::default();
    facts.model = MODEL;
    let (pool, cx) = (PoolFacts::default(), Constraints::default());
    let decision = engine.decide(&facts, &pool, &records, &cx, &mut Scratch::new());
    let first = decision.pick().and_then(|pick| pick.targets.first());
    assert_eq!(first, Some(&Target::of(&alone)), "the lighter engine");
    println!("the program's own scorer, over records made by hand:");
    println!("  an engine holds 3 requests over two ranks and a worker alone holds 2:");
    println!(
        "  the request goes to the worker alone, at place {}",
        alone.position
    );
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let settings = settings(PolicySettings::RoundRobin);
    let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
    let spec = AppliedSpec::validate(&settings.policy_document()?)?;
    let (program, task) = Program::start(plan, spec, None, send);
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the process"
    )]
    let _task = tokio::spawn(task);

    let addresses = ["http://worker-0:8000", FAILING, "http://worker-2:8000"];
    for address in addresses {
        let single = worker(address, WorkerType::Regular);
        assert!(program.join(single), "a free address joins");
    }
    // The yield hands the engine's task its first poll: there it reads the registry whole and tells
    // the document's stages each worker.
    tokio::task::yield_now().await;
    let asked = Asked {
        model: MODEL,
        headers: None,
        items: &[],
        tokens: None,
    };
    for request in 1..=4 {
        println!("request {request}:");
        let answer = program.serve(&asked);
        println!("  the client reads {}", answer.status);
    }

    for address in addresses {
        assert!(program.leave(address), "a worker that joined leaves");
    }
    // The registry's word of each leave woke the task: at this yield it tells the document's stages
    // each one.
    tokio::task::yield_now().await;
    let answer = program.serve(&asked);
    println!(
        "with no worker left the client reads {} after {} sends: {:?}",
        answer.status,
        answer.sent.len(),
        answer.unplaced
    );
    pairs(&asked).await?;
    encodes(&asked).await?;
    in_turn(&asked).await?;
    by_ring().await?;
    on_one_wire(&asked).await?;
    by_rule(&asked).await?;
    by_tree(&asked).await?;
    own_stage()
}

async fn pairs(asked: &Asked<'_>) -> Result<(), Box<dyn Error>> {
    let settings = pair_settings(PolicySettings::RoundRobin);
    let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
    let spec = AppliedSpec::validate(&settings.policy_document()?)?;
    let (program, task) = Program::start(plan, spec, None, send);
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the process"
    )]
    let _task = tokio::spawn(task);
    let prefills = ["http://prefill-0:8000", "http://prefill-1:8000"];
    let decodes = ["http://decode-0:8000", "http://decode-1:8000"];
    for address in prefills {
        let prefill = worker(address, WorkerType::Prefill);
        assert!(program.join(prefill), "a free address joins");
    }
    for address in decodes {
        let decode = worker(address, WorkerType::Decode);
        assert!(program.join(decode), "a free address joins");
    }
    tokio::task::yield_now().await;
    for request in 1..=2 {
        println!("a pair's request {request}:");
        let answer = program.serve(asked);
        println!("  the client reads {}", answer.status);
    }
    Ok(())
}

async fn encodes(asked: &Asked<'_>) -> Result<(), Box<dyn Error>> {
    let settings = encode_settings(PolicySettings::RoundRobin);
    let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
    let spec = AppliedSpec::validate(&settings.policy_document()?)?;
    let (program, task) = Program::start(plan, spec, None, send);
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the process"
    )]
    let _task = tokio::spawn(task);
    let fleet = [
        ("http://encode-0:8000", WorkerType::Encode),
        ("http://encode-1:8000", WorkerType::Encode),
        ("http://prefill-0:8000", WorkerType::Prefill),
        ("http://decode-0:8000", WorkerType::Decode),
    ];
    for (address, kind) in fleet {
        assert!(program.join(worker(address, kind)), "a free address joins");
    }
    tokio::task::yield_now().await;
    let items = [Identity::plain("the hash of an item's content")];
    let carrying = Asked {
        items: &items,
        ..*asked
    };
    println!("an encode request of one item:");
    let answer = program.serve(&carrying);
    println!("  the client reads {}", answer.status);
    println!("the same request with no item:");
    let answer = program.serve(asked);
    println!("  the client reads {}", answer.status);
    Ok(())
}

async fn in_turn(asked: &Asked<'_>) -> Result<(), Box<dyn Error>> {
    let settings = pair_settings(PolicySettings::RoundRobin);
    let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
    let mut document = settings.policy_document()?;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let spec = AppliedSpec::validate(&document)?;
    let (program, task) = Program::start(plan, spec, None, send);
    let program = program.in_turn();
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the process"
    )]
    let _task = tokio::spawn(task);
    let fleet = [
        ("http://prefill-0:8000", WorkerType::Prefill),
        ("http://decode-0:8000", WorkerType::Decode),
        ("http://decode-1:8000", WorkerType::Decode),
    ];
    for (address, kind) in fleet {
        assert!(program.join(worker(address, kind)), "a free address joins");
    }
    tokio::task::yield_now().await;
    for request in 1..=2 {
        println!("a pair's request {request}, sent in turn:");
        let answer = program.serve(asked);
        println!("  the client reads {}", answer.status);
    }
    Ok(())
}

async fn by_ring() -> Result<(), Box<dyn Error>> {
    let settings = settings(PolicySettings::ConsistentHashing);
    let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
    let spec = AppliedSpec::validate(&settings.policy_document()?)?;
    let (program, task) = Program::start(plan, spec, None, send);
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the process"
    )]
    let _task = tokio::spawn(task);
    let addresses = [
        "http://worker-0:8000",
        "http://worker-2:8000",
        "http://worker-3:8000",
    ];
    for address in addresses {
        let single = worker(address, WorkerType::Regular);
        assert!(program.join(single), "a free address joins");
    }
    tokio::task::yield_now().await;
    for key in ["session-a", "session-b"] {
        let lists = program.published(MODEL).ok_or("the model's generation")?;
        let walk: Vec<&str> = lists.ring().walked(key).collect();
        println!("the routing key {key}, whose walk of the program's ring is {walk:?}:");
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", HeaderValue::from_static(key));
        let asked = Asked {
            model: MODEL,
            headers: Some(&headers),
            items: &[],
            tokens: None,
        };
        for _ in 0..2 {
            let answer = program.serve(&asked);
            println!("  the client reads {}", answer.status);
        }
    }
    Ok(())
}

async fn on_one_wire(asked: &Asked<'_>) -> Result<(), Box<dyn Error>> {
    let settings = settings(PolicySettings::RoundRobin);
    let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
    let spec = AppliedSpec::validate(&settings.policy_document()?)?;
    let (program, task) = Program::start(plan, spec, None, send);
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the process"
    )]
    let _task = tokio::spawn(task);
    let fleet = [
        (FAILING, ConnectionMode::Grpc),
        ("http://worker-4:8000", ConnectionMode::Http),
        ("http://worker-5:8000", ConnectionMode::Grpc),
    ];
    for (address, transport) in fleet {
        let single = dialed(address, WorkerType::Regular, transport);
        assert!(program.join(single), "a free address joins");
    }
    tokio::task::yield_now().await;
    for request in 1..=3 {
        println!("request {request}, over two wires:");
        let answer = program.serve(asked);
        println!("  the client reads {}", answer.status);
    }
    Ok(())
}

async fn by_rule(asked: &Asked<'_>) -> Result<(), Box<dyn Error>> {
    let fleets = [
        (&[ANSWERING, FAILING][..], "beside one that is not serving"),
        (&[ANSWERING][..], "alone"),
    ];
    for (addresses, how) in fleets {
        let settings = settings(PolicySettings::RoundRobin);
        let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
        let spec = AppliedSpec::validate(&settings.policy_document()?)?;
        let (program, task) = Program::start(plan, spec, None, send);
        #[expect(
            clippy::disallowed_methods,
            reason = "the engine's task runs for the life of the process"
        )]
        let _task = tokio::spawn(task);
        for address in addresses {
            let single = worker(address, WorkerType::Regular);
            assert!(program.join(single), "a free address joins");
        }
        tokio::task::yield_now().await;
        println!("a request over a worker that answers it itself, {how}:");
        let answer = program.serve(asked);
        match answer.unplaced {
            Some(unplaced) => println!("  the client reads {}: {unplaced:?}", answer.status),
            None => println!("  the client reads {}", answer.status),
        }
    }
    Ok(())
}

async fn by_tree(asked: &Asked<'_>) -> Result<(), Box<dyn Error>> {
    let policy = PolicySettings::of_label("cache_aware").ok_or("a policy of that name")?;
    let settings = settings(policy);
    let plan = Plan::of(&settings).ok_or("a mode the program serves")?;
    let spec = AppliedSpec::validate(&settings.policy_document()?)?;
    let (program, task) = Program::start(plan, spec, None, send);
    #[expect(
        clippy::disallowed_methods,
        reason = "the engine's task runs for the life of the process"
    )]
    let _task = tokio::spawn(task);
    let addresses = [
        "http://worker-0:8000",
        "http://worker-2:8000",
        "http://worker-3:8000",
    ];
    for address in addresses {
        let single = worker(address, WorkerType::Regular);
        assert!(program.join(single), "a free address joins");
    }
    tokio::task::yield_now().await;
    let mut said: Vec<u32> = (0..1024).collect();
    for turn in 1..=3 {
        println!("turn {turn} of a conversation, {} tokens:", said.len());
        let answer = program.serve(&Asked {
            tokens: Some(&said),
            ..*asked
        });
        println!("  the client reads {}", answer.status);
        said.extend(turn * 100_000..turn * 100_000 + 16);
    }
    let other: Vec<u32> = (500_000..501_024).collect();
    println!(
        "the first turn of another conversation, {} tokens:",
        other.len()
    );
    let answer = program.serve(&Asked {
        tokens: Some(&other),
        ..*asked
    });
    println!("  the client reads {}", answer.status);
    let tree = program.tree(MODEL).ok_or("the model's tree")?;
    println!(
        "the program's tree holds {} tokens",
        tree.total_token_size()
    );
    program.trim(1_100);
    let left = tree.total_token_size();
    println!("  behind the program's pass at 1100 tokens, {left}");
    let last = answer.sent.last().ok_or("a turn that was sent")?;
    assert!(program.leave(last), "a worker that joined leaves");
    let left = tree.total_token_size();
    println!("  with {last} gone, {left}");
    Ok(())
}
