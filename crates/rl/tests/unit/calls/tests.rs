use super::*;

fn reply(success: bool, message: &str) -> RankReply {
    RankReply {
        success,
        message: message.to_string(),
    }
}

/// Every rank must succeed; a failure names the failing ranks' distinct
/// words, never a succeeding rank's.
#[test]
fn the_answer_succeeds_only_when_every_rank_did() {
    let (status, body) = route_answer(&[reply(true, ""), reply(true, "")]);
    assert_eq!(status, 200);
    assert_eq!(body, json!({"success": true, "message": ""}));

    let (status, body) = route_answer(&[
        reply(true, "ok"),
        reply(false, "a pause is already in progress"),
        reply(false, "a pause is already in progress"),
    ]);
    assert_eq!(status, 400);
    assert_eq!(
        body,
        json!({"success": false, "message": "a pause is already in progress"})
    );
}

/// A reply's message is searched among the kept ones by a walk while fewer
/// than `WALKED_MESSAGES` are kept and by one search of a set from there. A
/// walk takes a step a kept message, fewer than `WALKED_MESSAGES`; a search
/// of the set takes one, and the set is filled once, a step a kept message.
/// Every rank of the first shape fails with words of its own and every
/// rank's words come a second time: its steps are at most one a reply and
/// `WALKED_MESSAGES` squared more. The second shape keeps one message fewer
/// than `WALKED_MESSAGES` over 512 replies: every reply walks. No search
/// goes uncounted, and the answer joins the first occurrence of each
/// message in the order of the ranks.
#[test]
fn a_message_is_searched_in_a_bounded_number_of_steps() {
    for ranks in [8, 64, 512] {
        let words: Vec<String> = (0..ranks)
            .map(|rank| format!("rank {rank} failed"))
            .collect();
        let replies: Vec<RankReply> = words
            .iter()
            .chain(&words)
            .map(|message| reply(false, message))
            .collect();
        SEARCH_STEPS.with(|steps| steps.set(0));
        let (status, body) = route_answer(&replies);
        let steps = SEARCH_STEPS.with(std::cell::Cell::get);
        assert_eq!(status, 400);
        assert_eq!(body, json!({"success": false, "message": words.join("; ")}));
        let most = replies.len() + WALKED_MESSAGES * WALKED_MESSAGES;
        assert!(
            (replies.len() - 1..=most).contains(&steps),
            "{ranks} ranks: {steps} steps"
        );
    }
    // The first replies walk the 0 to 14 messages kept before them (105
    // steps); every later reply walks to its own message, 1 to 15 steps (120
    // steps a round of the messages: 33 rounds and two replies more).
    let words: Vec<String> = (1..WALKED_MESSAGES)
        .map(|word| format!("failure {word}"))
        .collect();
    let replies: Vec<RankReply> = words
        .iter()
        .cycle()
        .take(512)
        .map(|message| reply(false, message))
        .collect();
    SEARCH_STEPS.with(|steps| steps.set(0));
    let (status, body) = route_answer(&replies);
    let steps = SEARCH_STEPS.with(std::cell::Cell::get);
    assert_eq!(status, 400);
    assert_eq!(body, json!({"success": false, "message": words.join("; ")}));
    assert_eq!(steps, 105 + 33 * 120 + 3, "15 messages over 512 replies");
}
