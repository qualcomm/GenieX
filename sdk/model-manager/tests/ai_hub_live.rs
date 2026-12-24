// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

//! Live checks against the public Qualcomm AI Hub bucket (network
//! required; the end-to-end pull is ~650 MB):
//!
//!   cargo test --test ai_hub_live -- --ignored
//!
//! Phi-3.5-Mini-Instruct only ships the older Genie layout, so it must be refused.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use geniex_model::executor::ProgressCallback;
use geniex_model::pull::pull_with_source;
use geniex_model::source::ai_hub::{AiHubConfig, AiHubSource};
use geniex_model::source::ModelSource;
use geniex_model::test_support::temp_store;
use geniex_model::transport::{HttpTransport, ReqwestTransport};

const AI_HUB_BASE_URL: &str =
    "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models";
const X_ELITE: &str = "qualcomm-snapdragon-x-elite";
const PHI: &str = "Phi-3.5-Mini-Instruct";
const QWEN: &str = "Qwen3-0.6B";
const QWEN_STORED_NAME: &str = "qualcomm/Qwen3-0.6B";

fn source(
    model: &str,
    chipset: &str,
    cache: &std::path::Path,
    transport: Arc<dyn HttpTransport>,
) -> AiHubSource {
    let cfg = AiHubConfig::new(
        AI_HUB_BASE_URL.to_string(),
        "v0.60.0".to_string(),
        chipset.to_string(),
        cache.join("aihub"),
        true,
    );
    AiHubSource::with_transport(
        model.to_string(),
        format!("qualcomm/{model}"),
        cfg,
        transport,
    )
}

/// manifest.json parses and still lists the model; no payload download.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore]
async fn live_manifest_resolves_phi_model() {
    let tmp = tempfile::tempdir().unwrap();
    let transport = Arc::new(ReqwestTransport::new().unwrap());
    let err = source(PHI, "definitely-not-a-real-chipset", tmp.path(), transport)
        .plan()
        .await
        .expect_err("expected chipset mismatch error");
    let msg = err.to_string();
    assert!(
        msg.contains("not available") || msg.contains("not found in platform.json"),
        "{msg}"
    );
}

/// Refused from the archive's file list; no payload download.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore]
async fn live_legacy_genie_bundle_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let transport: Arc<dyn HttpTransport> = Arc::new(ReqwestTransport::new().unwrap());
    let err = source(PHI, X_ELITE, tmp.path(), transport.clone())
        .plan()
        .await
        .expect_err("expected legacy layout error");
    assert!(
        err.to_string().contains("older Genie bundle layout"),
        "{err}"
    );

    source(QWEN, X_ELITE, tmp.path(), transport)
        .plan()
        .await
        .expect("a current bundle must still resolve");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore]
async fn live_qwen3_0_6b_e2e_pull() {
    let (store, tmp) = temp_store();
    let invoked = Arc::new(AtomicBool::new(false));
    let invoked_cl = invoked.clone();
    let cb: ProgressCallback = Box::new(move |_| {
        invoked_cl.store(true, Ordering::SeqCst);
        true
    });
    let transport: Arc<dyn HttpTransport> = Arc::new(ReqwestTransport::new().unwrap());
    let src = source(QWEN, X_ELITE, tmp.path(), transport.clone());
    pull_with_source(
        &store,
        QWEN_STORED_NAME,
        Box::new(src),
        transport,
        Some(&cb),
    )
    .await
    .expect("live AI Hub pull failed");
    assert!(
        invoked.load(Ordering::SeqCst),
        "progress callback never fired"
    );

    let mf = store.get_manifest(QWEN_STORED_NAME).expect("manifest");
    assert_eq!(
        (mf.plugin_id.as_str(), mf.precision.as_str()),
        ("qairt", "")
    );
    let entry = mf.model_file.get("W4A16").expect("W4A16 precision entry");
    assert!(
        entry.name.ends_with(".bin") && entry.downloaded,
        "{entry:?}"
    );

    let model_dir = tmp.path().join("models").join(QWEN_STORED_NAME);
    assert!(
        model_dir.join(&entry.name).exists(),
        "entrypoint missing on disk"
    );
    assert!(
        mf.extra_files.iter().any(|f| f.name == "tokenizer.json"),
        "{:?}",
        mf.extra_files
    );
    let on_disk: Vec<String> = std::fs::read_dir(&model_dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(!on_disk.iter().any(|n| n.ends_with(".zip")), "{on_disk:?}");
}
