use image::{DynamicImage, Rgb, RgbImage};
use llm_multimodal::{
    configure_parallelism, vision::processors::Qwen2VLProcessor, Parallelism, VisionPreProcessor,
};

#[cfg(target_os = "linux")]
fn thread_names() -> std::io::Result<Vec<String>> {
    std::fs::read_dir("/proc/self/task")?
        .map(|task| {
            let task = task?;
            let name = std::fs::read_to_string(task.path().join("comm"))?;
            Ok(name.trim().to_string())
        })
        .collect()
}

fn large_image() -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_pixel(1792, 1344, Rgb([90, 160, 30])))
}

#[test]
fn inline_mode_preprocesses_without_creating_threads() {
    assert_eq!(
        configure_parallelism(Parallelism::Inline),
        Ok(()),
        "this test must own the process's mode"
    );
    #[cfg(target_os = "linux")]
    let before = thread_names().expect("read Linux thread names");
    let processor = Qwen2VLProcessor::new();
    let out = processor.preprocess(&[&large_image()]).expect("preprocess");
    assert!(out.total_feature_tokens() > 0);
    #[cfg(target_os = "linux")]
    {
        use llm_multimodal::vision::execution::POOL_THREAD_NAME_PREFIX;

        let after = thread_names().expect("read Linux thread names");
        assert!(
            !after
                .iter()
                .any(|name| name.starts_with(POOL_THREAD_NAME_PREFIX)),
            "inline mode spawned pool threads: {after:?}"
        );
        assert_eq!(
            after.len(),
            before.len(),
            "inline mode changed the thread count"
        );
    }
}
