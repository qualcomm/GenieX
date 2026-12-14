// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

//! Resolve a model's remote candidate quantizations without downloading.

use crate::error::Result;
use crate::manifest::infer::quant_sort_key;
use crate::manifest::ModelType;
use crate::pull::{prepare, PullRequest};
use crate::source::Plan;
use crate::store::Store;

/// Sorted in [`ModelQuery::candidates`]; the head is the recommended pick.
#[derive(Debug, Clone)]
pub struct QuantCandidate {
    pub quant: String,
    pub size: i64,
}

#[derive(Debug, Clone)]
pub struct ModelQuery {
    pub model_name: String,
    pub model_type: ModelType,
    pub plugin_id: String,
    pub candidates: Vec<QuantCandidate>,
}

pub async fn query(store: &Store, mut req: PullRequest) -> Result<ModelQuery> {
    let (source, _) = prepare(store, &mut req)?;
    let plan = source.plan().await?;
    Ok(model_query_from_plan(req.model_name, plan))
}

fn model_query_from_plan(model_name: String, plan: Plan) -> ModelQuery {
    let mut candidates: Vec<QuantCandidate> = plan
        .manifest
        .model_file
        .keys()
        .map(|quant| QuantCandidate {
            quant: quant.clone(),
            size: plan.manifest.quant_size(quant),
        })
        .collect();
    // Rank only: a remote listing's size, not the tag, breaks ties here.
    candidates.sort_by(|a, b| {
        quant_sort_key(&a.quant)
            .0
            .cmp(&quant_sort_key(&b.quant).0)
            .then_with(|| a.size.cmp(&b.size))
            .then_with(|| a.quant.cmp(&b.quant))
    });

    ModelQuery {
        model_name,
        model_type: plan.manifest.model_type,
        plugin_id: plan.manifest.plugin_id,
        candidates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::Plan;
    use crate::test_support::{file_info, manifest};

    #[test]
    fn candidate_size_sums_every_shard_of_the_quant() {
        let mut m = manifest(
            "Org/Repo",
            [
                (
                    "Q4_K_M",
                    file_info("Q4_K_M/m-Q4_K_M-00001-of-00002.gguf", 10),
                ),
                ("Q8_0", file_info("m-Q8_0.gguf", 7)),
            ],
        );
        m.extra_files = vec![
            file_info("Q4_K_M/m-Q4_K_M-00002-of-00002.gguf", 500),
            file_info("Q8_0/m-Q8_0-00002-of-00002.gguf", 9_000),
        ];
        let q = model_query_from_plan(
            "Org/Repo".to_string(),
            Plan {
                manifest: m,
                files: Vec::new(),
            },
        );
        let sizes: Vec<_> = q
            .candidates
            .iter()
            .map(|c| (c.quant.as_str(), c.size))
            .collect();
        assert_eq!(sizes, [("Q4_K_M", 510), ("Q8_0", 7)]);
    }

    fn candidates(quants: &[(&str, i64)]) -> Vec<String> {
        let plan = Plan {
            manifest: manifest(
                "Org/Repo",
                quants
                    .iter()
                    .map(|(q, size)| (*q, file_info(&format!("model-{q}.gguf"), *size))),
            ),
            files: Vec::new(),
        };
        let q = model_query_from_plan("Org/Repo".to_string(), plan);
        q.candidates.into_iter().map(|c| c.quant).collect()
    }

    #[test]
    fn sorts_priority_first_then_size() {
        let got = candidates(&[
            ("Q8_0", 1_800),
            ("Q5_K_M", 1_200),
            ("Q4_K_M", 1_000),
            ("Q4_0", 900),
        ]);
        assert_eq!(got, ["Q4_0", "Q4_K_M", "Q8_0", "Q5_K_M"]);
        assert!(candidates(&[]).is_empty());
    }
}
