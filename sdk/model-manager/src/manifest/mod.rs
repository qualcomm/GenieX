// Copyright (c) 2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

pub(crate) mod gguf;
pub mod infer;

use serde::{Deserialize, Deserializer, Serialize};
use std::collections::HashMap;

/// The key for `wanted`: exact, else its `UD-` form, so a bare tag still finds an
/// Unsloth Dynamic quant (and manifests written before `UD-` was kept keep working).
pub(crate) fn find_quant<'a, V>(map: &'a HashMap<String, V>, wanted: &str) -> Option<&'a String> {
    let key = map
        .get_key_value(wanted)
        .or_else(|| map.get_key_value(&format!("{}{wanted}", infer::UD_PREFIX)))?;
    Some(key.0)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ModelType {
    #[serde(rename = "llm")]
    Llm,
    #[serde(rename = "vlm")]
    Vlm,
    #[serde(rename = "asr")]
    Asr,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelFileInfo {
    #[serde(rename = "Name")]
    pub name: String,
    #[serde(rename = "Downloaded")]
    pub downloaded: bool,
    #[serde(rename = "Size")]
    pub size: i64,
}

/// Shipped manifests may write empty fields as `null`; `#[serde(default)]` only
/// covers absent keys.
fn null_as_default<'de, T, D>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// `geniex.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    #[serde(rename = "Name")]
    pub name: String,
    #[serde(rename = "ModelName")]
    pub model_name: String,
    #[serde(rename = "ModelType")]
    pub model_type: ModelType,
    #[serde(rename = "PluginId")]
    pub plugin_id: String,
    /// Read-only compat for old QAIRT manifests; new ones key `ModelFile` by precision.
    #[serde(
        rename = "Precision",
        default,
        skip_serializing_if = "String::is_empty"
    )]
    pub precision: String,
    #[serde(rename = "ModelFile", default, deserialize_with = "null_as_default")]
    pub model_file: HashMap<String, ModelFileInfo>,
    #[serde(rename = "MMProjFile", default, deserialize_with = "null_as_default")]
    pub mmproj_file: ModelFileInfo,
    #[serde(
        rename = "TokenizerFile",
        default,
        deserialize_with = "null_as_default"
    )]
    pub tokenizer_file: ModelFileInfo,
    #[serde(rename = "ExtraFiles", default, deserialize_with = "null_as_default")]
    pub extra_files: Vec<ModelFileInfo>,
}

impl ModelManifest {
    pub fn downloaded_files(&self) -> impl Iterator<Item = &ModelFileInfo> {
        self.model_file
            .values()
            .chain([&self.mmproj_file, &self.tokenizer_file])
            .chain(&self.extra_files)
            .filter(|f| f.downloaded)
    }

    pub fn total_size(&self) -> i64 {
        self.downloaded_files().map(|f| f.size).sum()
    }

    /// Bytes behind one quant: its entrypoint plus the sibling shards in `extra_files`.
    pub fn quant_size(&self, quant: &str) -> i64 {
        let Some(entry) = self.model_file.get(quant) else {
            return 0;
        };
        let Some(stem) = infer::shard_stem(&entry.name) else {
            return entry.size;
        };
        let siblings = self
            .extra_files
            .iter()
            .filter(|f| infer::shard_stem(&f.name) == Some(stem))
            .map(|f| f.size);
        entry.size + siblings.sum::<i64>()
    }

    /// Fold in what an earlier pull of the same model left on disk.
    pub(crate) fn merge_existing(&mut self, existing: ModelManifest) {
        for (quant, info) in existing.model_file {
            // The same file under a pre-`UD-` key would be counted twice.
            if self.model_file.values().any(|f| f.name == info.name) {
                continue;
            }
            self.model_file.entry(quant).or_insert(info);
        }
        let known: std::collections::HashSet<String> =
            self.extra_files.iter().map(|f| f.name.clone()).collect();
        self.extra_files.extend(
            existing
                .extra_files
                .into_iter()
                .filter(|f| !known.contains(&f.name)),
        );
        if self.mmproj_file.name.is_empty() {
            self.mmproj_file = existing.mmproj_file;
        }
        if self.tokenizer_file.name.is_empty() {
            self.tokenizer_file = existing.tokenizer_file;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_support::{file_info, manifest};

    #[test]
    fn merge_existing_keeps_one_entry_per_file_across_the_ud_rename() {
        let mut fresh = manifest("Org/R", [("UD-Q4_K_XL", file_info("m-UD-Q4_K_XL.gguf", 5))]);
        let old = manifest(
            "Org/R",
            [
                ("Q4_K_XL", file_info("m-UD-Q4_K_XL.gguf", 5)),
                ("Q8_0", file_info("m-Q8_0.gguf", 9)),
            ],
        );
        fresh.merge_existing(old);
        let mut keys: Vec<_> = fresh.model_file.keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(keys, ["Q8_0", "UD-Q4_K_XL"]);
        assert_eq!(fresh.total_size(), 14);
    }
}
