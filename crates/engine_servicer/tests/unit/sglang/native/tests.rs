//! The encode plan of a prepared prefill control, by cases: every refusal
//! `parse_external_encode` holds, and the plans it lets through.

use tonic::Code;

use super::*;

const A: &str = "http://127.0.0.1:5000";
const B: &str = "http://127.0.0.1:5001";

/// The limits of these cases: eight media items a request.
fn limits() -> Limits {
    Limits {
        images: 8,
        ..Limits::default()
    }
}

/// A control of one endpoint and no lists: the form before the split plan.
fn single(endpoint: &str, images: u32, videos: u32) -> proto::PrefillStart {
    proto::PrefillStart {
        encoder_receive_endpoint: endpoint.into(),
        image_count: images,
        video_count: videos,
        ..Default::default()
    }
}

/// A control that splits its media over the endpoints `[A, B]`.
fn split(
    images: u32,
    image_counts: &[u32],
    videos: u32,
    video_counts: &[u32],
) -> proto::PrefillStart {
    proto::PrefillStart {
        encoder_receive_endpoints: vec![A.into(), B.into()],
        image_count: images,
        video_count: videos,
        encoder_image_counts: image_counts.to_vec(),
        encoder_video_counts: video_counts.to_vec(),
        ..Default::default()
    }
}

#[track_caller]
fn assert_refused(control: &proto::PrefillStart) {
    let status = parse_external_encode(control, limits()).unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument, "{control:?}");
    assert_eq!(
        status.message(),
        "invalid prepared encode plan",
        "{control:?}"
    );
}

#[track_caller]
fn accepted(control: &proto::PrefillStart) -> ManagedExternalEncode {
    parse_external_encode(control, limits()).unwrap()
}

#[test]
fn more_media_than_the_limit_is_refused() {
    // Images and videos count together: eight pass, the ninth is refused.
    assert_eq!(
        accepted(&single(A, 7, 1)),
        ManagedExternalEncode::single(A, 7, 1)
    );
    assert_refused(&single(A, 8, 1));
    assert_refused(&single(A, 0, 9));
}

#[test]
fn a_media_sum_past_the_integer_is_refused() {
    assert_refused(&single(A, u32::MAX, 1));
    assert_refused(&single(A, 1, u32::MAX));
}

#[test]
fn an_image_count_list_without_an_endpoint_list_is_refused() {
    let mut control = single(A, 2, 0);
    control.encoder_image_counts = vec![2];
    assert_refused(&control);
}

#[test]
fn a_video_count_list_without_an_endpoint_list_is_refused() {
    let mut control = single(A, 0, 2);
    control.encoder_video_counts = vec![2];
    assert_refused(&control);
}

#[test]
fn media_without_an_endpoint_is_refused() {
    assert_refused(&single("", 1, 0));
    assert_refused(&single("", 0, 1));
}

#[test]
fn no_media_is_a_plan_without_media() {
    for endpoint in ["", A] {
        let plan = accepted(&single(endpoint, 0, 0));
        assert_eq!(plan, ManagedExternalEncode::single(endpoint, 0, 0));
        assert!(plan.image_counts.is_empty() && plan.video_counts.is_empty());
        assert!(!plan.has_media());
    }
}

#[test]
fn one_endpoint_without_lists_is_the_single_plan() {
    let plan = accepted(&single(A, 2, 1));
    assert_eq!(plan.encoder_urls, [A]);
    assert_eq!(plan.image_counts, [2]);
    assert_eq!(plan.video_counts, [1]);
    assert!(plan.has_media());
    // A kind with no item keeps no list, as before the split plan.
    assert_eq!(
        accepted(&single(A, 0, 1)),
        ManagedExternalEncode::single(A, 0, 1)
    );
    assert!(accepted(&single(A, 0, 1)).image_counts.is_empty());
}

#[test]
fn an_endpoint_list_without_media_is_refused() {
    assert_refused(&split(0, &[], 0, &[]));
}

#[test]
fn more_endpoints_than_media_is_refused() {
    assert_refused(&split(1, &[1, 0], 0, &[]));
    assert_refused(&split(0, &[], 1, &[0, 1]));
}

#[test]
fn an_empty_endpoint_in_the_list_is_refused() {
    let mut control = split(2, &[1, 1], 0, &[]);
    assert_eq!(accepted(&control).encoder_urls, [A, B]);
    control.encoder_receive_endpoints[1].clear();
    assert_refused(&control);
}

#[test]
fn a_list_for_a_kind_with_no_item_is_refused() {
    assert_refused(&split(0, &[0, 0], 2, &[1, 1]));
    assert_refused(&split(2, &[1, 1], 0, &[0, 0]));
}

#[test]
fn a_count_list_of_another_length_than_the_endpoints_is_refused() {
    // Too short, then too long: the long list still sums to its count and
    // leaves no endpoint empty.
    assert_refused(&split(2, &[2], 0, &[]));
    assert_refused(&split(3, &[1, 1, 1], 0, &[]));
    assert_refused(&split(0, &[], 2, &[2]));
    assert_refused(&split(0, &[], 3, &[1, 1, 1]));
}

#[test]
fn a_count_list_that_does_not_sum_to_its_count_is_refused() {
    assert_refused(&split(3, &[1, 1], 0, &[]));
    assert_refused(&split(2, &[2, 1], 0, &[]));
    assert_refused(&split(0, &[], 3, &[1, 1]));
    assert_refused(&split(0, &[], 2, &[2, 1]));
}

#[test]
fn a_count_list_whose_sum_passes_the_integer_is_refused() {
    // A wrapping sum of `u32::MAX` and 2 would read 1, the count named.
    assert_refused(&split(1, &[u32::MAX, 2], 1, &[0, 1]));
    assert_refused(&split(1, &[0, 1], 1, &[u32::MAX, 2]));
}

#[test]
fn an_endpoint_with_no_item_is_refused() {
    assert_refused(&split(2, &[2, 0], 0, &[]));
    assert_refused(&split(0, &[], 2, &[0, 2]));
    assert_refused(&split(1, &[1, 0], 1, &[1, 0]));
}

#[test]
fn a_split_plan_passes_with_its_lists_as_given() {
    let plan = accepted(&split(4, &[2, 2], 1, &[1, 0]));
    assert_eq!(plan.encoder_urls, [A, B]);
    assert_eq!(plan.image_counts, [2, 2]);
    assert_eq!(plan.video_counts, [1, 0]);
    assert!(plan.has_media());
    // One kind alone keeps the other list empty; an endpoint may hold one kind.
    assert!(accepted(&split(2, &[1, 1], 0, &[])).video_counts.is_empty());
    assert!(accepted(&split(0, &[], 2, &[1, 1])).image_counts.is_empty());
    assert_eq!(
        accepted(&split(1, &[1, 0], 1, &[0, 1])).video_counts,
        [0, 1]
    );
}

#[test]
fn local_encode_plan_parses_within_limit_and_refuses_invalid() {
    let valid = proto::PrefillStart {
        image_count: 1,
        video_count: 1,
        local_encode: true,
        local_media_items: vec![
            proto::LocalMediaItem {
                url: "https://example.com/img.png".into(),
                modality: "image".into(),
                detail: Some("high".into()),
            },
            proto::LocalMediaItem {
                url: "https://example.com/clip.mp4".into(),
                modality: "video".into(),
                detail: None,
            },
        ],
        ..Default::default()
    };
    let parsed = accepted(&valid);
    assert!(parsed.local_encode);
    assert!(parsed.has_media());
    assert!(parsed.encoder_urls.is_empty());

    let mut over_limit = valid.clone();
    over_limit.image_count = 8;
    over_limit.local_media_items.resize(
        9,
        proto::LocalMediaItem {
            url: "https://example.com/extra.png".into(),
            modality: "image".into(),
            detail: None,
        },
    );
    assert_refused(&over_limit);
}
