use super::*;

fn options(include_usage: Option<bool>, continuous: Option<bool>) -> StreamOptions {
    StreamOptions {
        include_usage,
        continuous_usage_stats: continuous,
        ..StreamOptions::default()
    }
}

#[test]
fn the_model_refines_only_the_selected_profile() {
    assert_eq!(
        Wire::of(ProviderProfile::DeepSeek, "MiniMax-M3.1-Flash"),
        Wire::DeepSeek
    );
    assert_eq!(Wire::of(ProviderProfile::Minimax, "opaque"), Wire::Minimax);
    for profile in [
        ProviderProfile::Generic,
        ProviderProfile::OpenAi,
        ProviderProfile::Kimi,
        ProviderProfile::Zai,
    ] {
        assert_eq!(
            Wire::of(profile, "MiniMax-M3.1-Flash"),
            Wire::OpenAi,
            "{profile:?}"
        );
    }
    for (model, wire) in [
        ("deepseek-flash", Wire::DeepSeek),
        ("MiniMax-M3", Wire::Minimax),
        ("MiniMax-M3.1-Flash", Wire::MinimaxM31Flash),
        ("gpt-4o", Wire::OpenAi),
        ("self-hosted-model", Wire::OpenAi),
    ] {
        assert_eq!(Wire::for_model(model, None), wire, "{model}");
    }
    for (alias, canonical, wire) in [
        ("unrecorded/fast", "MiniMax-M3", Wire::Minimax),
        (
            "unrecorded/fast",
            "MiniMax-M3.1-Flash",
            Wire::MinimaxM31Flash,
        ),
        ("unrecorded/MiniMax-M3", "MiniMax-M3.1-Flash", Wire::Minimax),
        (
            "unrecorded/MiniMax-M3.1-Flash",
            "MiniMax-M3",
            Wire::MinimaxM31Flash,
        ),
    ] {
        assert_eq!(Wire::for_model(alias, Some(canonical)), wire, "{alias}");
    }

    const PROD: &str = "chained/prod";
    ProviderProfile::register_model_aliases([
        ("chained/MiniMax-M3", PROD),
        (PROD, "chained/MiniMax-M3.1-Flash"),
    ]);
    let found = Wire::for_model("chained/fast", Some(PROD));
    assert_eq!(found, Wire::Minimax);
}

#[test]
fn openai_stream_reads_the_clients_options() {
    let shape = |reports_usage, continuous_usage| StreamShape {
        reports_usage,
        usage_null_placeholder: reports_usage,
        continuous_usage,
        final_usage_on: FinalUsageOn::UsageChunk,
    };
    for wire in [Wire::OpenAi, Wire::Minimax, Wire::MinimaxM31Flash] {
        assert_eq!(wire.stream(None), shape(false, false), "{wire:?}");
        for (include, continuous, expected) in [
            (Some(true), Some(true), shape(true, true)),
            (Some(true), None, shape(true, false)),
            (Some(false), Some(true), shape(false, false)),
            (None, Some(true), shape(false, false)),
        ] {
            assert_eq!(
                wire.stream(Some(&options(include, continuous))),
                expected,
                "{wire:?} {include:?} {continuous:?}"
            );
        }
    }
    assert!(FinalUsageOn::UsageChunk.sends_usage_chunk());
    assert!(!FinalUsageOn::UsageChunk.carries(2, 2));
}

#[test]
fn deepseek_stream_closes_on_the_last_finish_chunk() {
    for (include, placeholder) in [(None, false), (Some(false), false), (Some(true), true)] {
        let shape = Wire::DeepSeek.stream(Some(&options(include, Some(true))));
        assert_eq!(
            shape,
            StreamShape {
                reports_usage: true,
                usage_null_placeholder: placeholder,
                continuous_usage: false,
                final_usage_on: FinalUsageOn::LastFinish,
            },
            "{include:?}"
        );
    }
    assert!(Wire::DeepSeek.stream(None).reports_usage);
    assert!(!FinalUsageOn::LastFinish.sends_usage_chunk());
    assert!(FinalUsageOn::LastFinish.carries(2, 2));
    assert!(!FinalUsageOn::LastFinish.carries(1, 2));
}

#[test]
fn rechunk_names_its_vendor() {
    for wire in [
        Wire::OpenAi,
        Wire::DeepSeek,
        Wire::Minimax,
        Wire::MinimaxM31Flash,
    ] {
        assert_eq!(
            wire.rechunk_policy().is_some(),
            matches!(wire, Wire::Minimax | Wire::MinimaxM31Flash),
            "{wire:?}"
        );
    }
    assert_eq!(Wire::Minimax.rechunk_policy(), Some(minimax::RECHUNK));
}
