use super::*;

fn held_to_a_delay_of_nine(sent: &DispatchCredit, row: &Candidate) {
    let sent_at = START + u64::from(DELAY);
    let reported = |behind: u64| Candidate {
        load: Some(LoadRow::default()),
        load_sampled_at_micros: sent_at + behind,
        ..*row
    };
    let facts = clock(sent_at + 9_700);
    assert_eq!(sent.read(&facts, &reported(8_999)).requests, 2);
    assert_eq!(sent.read(&facts, &reported(9_000)).requests, 0);
}

#[derive(Debug)]
struct SentUnder {
    sent: Arc<DispatchCredit>,
    most: u32,
}

impl Filter for SentUnder {
    fn name(&self) -> &'static str {
        "sent-under"
    }

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        self.sent.read(facts, candidate).requests < self.most
    }
}

#[test]
fn a_registered_filter_reads_the_sends_of_its_profile() {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Most {
        requests: u32,
    }

    let readers = Readers::default();
    let kept = Arc::clone(&readers);
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter_with("sent-under", move |build| {
            let Most { requests } = build.params()?;
            let sent = build.dispatch_credit();
            kept.lock().push(Arc::clone(&sent));
            Ok(Box::new(SentUnder {
                sent,
                most: requests,
            }))
        })
        .expect("a free name");
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": {
            "work": {
                "sent_ttl_ms": 24_001,
                "sent_report_delay_ms": 9,
                "filter": [{ "sent-under": { "requests": 2 } }],
                "pick": "random"
            }
        }
    }))
    .expect("a document");
    let engine = document
        .validate_in(&catalog, &[])
        .expect("the filter reads the sends the limit ages");
    assert_eq!(engine.sent_credits.len(), 1);

    let a = row(127, 3);
    let b = row(131, a.dp_rank);
    let facts = clock(START + 700);
    let filter = &engine.profiles()[0].filters[0];
    let keeps = |row: &Candidate| filter.keep(&facts, row, &Constraints::default());
    send(&engine, &a, START, TOKENS);
    assert!(keeps(&a) && keeps(&b), "one send is under two");
    send(&engine, &a, START, TOKENS);
    assert!(!keeps(&a), "two sends are not under two");
    assert!(keeps(&b), "another row's sends are its own");
    assert_eq!(
        readers.lock()[0].read(&facts, &a),
        CreditedDispatches {
            requests: 2,
            tokens: 2 * u64::from(TOKENS),
            ..CreditedDispatches::default()
        }
    );
    held_to_a_delay_of_nine(&readers.lock()[0], &a);
}

#[derive(Debug)]
struct LeastSent {
    sent: Arc<DispatchCredit>,
}

impl Lifecycle for LeastSent {}

impl framework::Picker for LeastSent {
    fn name(&self) -> &'static str {
        "least-sent"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut decision::Targets,
    ) {
        let sent = |row: &&u32| self.sent.read(facts, &candidates[**row as usize]).requests;
        if let Some(&row) = kept.iter().min_by_key(sent) {
            out.push(pickers::target_of(&candidates[row as usize]));
        }
    }
}

#[test]
fn a_registered_picker_reads_the_sends_of_its_profile() {
    let readers = Readers::default();
    let kept = Arc::clone(&readers);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker_with("least-sent", move |build| {
            let sent = build.dispatch_credit();
            kept.lock().push(Arc::clone(&sent));
            Ok(Box::new(LeastSent { sent }))
        })
        .expect("a free name");
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": API_VERSION,
        "generation": 4,
        "profiles": {
            "work": {
                "sent_ttl_ms": 24_001,
                "sent_report_delay_ms": 9,
                "filter": ["healthy"],
                "score": ["least-requests"],
                "pick": "least-sent"
            }
        }
    }))
    .expect("a document");
    let engine = document
        .validate_in(&catalog, &[])
        .expect("the picker reads the sends the limit ages");
    assert_eq!(engine.sent_credits.len(), 1);

    let a = row(127, 3);
    let facts = clock(START + 700);
    send(&engine, &a, START, TOKENS);
    send(&engine, &a, START, TOKENS);
    assert_eq!(
        readers.lock()[0].read(&facts, &a),
        CreditedDispatches {
            requests: 2,
            tokens: 2 * u64::from(TOKENS),
            ..CreditedDispatches::default()
        }
    );
    held_to_a_delay_of_nine(&readers.lock()[0], &a);
}
