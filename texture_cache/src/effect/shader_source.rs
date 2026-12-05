//! Closed, per-pass filter source selection. Arithmetic stays literal WGSL.

pub(super) const ENTRIES: [&str; 11] = [
    "fs_load_units",
    "fs_matrix",
    "fs_taps",
    "fs_halve",
    "fs_reconstruct",
    "fs_shadow",
    "fs_line",
    "fs_store",
    "fs_load_native",
    "fs_short_taps",
    "fs_broadcast",
];

pub(super) fn source(entry: usize) -> String {
    assert!(entry < ENTRIES.len(), "invalid filter shader entry");
    let mut out = String::new();
    if matches!(entry, 2 | 6) {
        out.push_str(include_str!("../shader/pairwise.wgsl"));
    }
    if entry == 1 {
        out.push_str(include_str!("../shader/divide.wgsl"));
    }
    out.push_str(&sections(include_str!("../shader/effect.wgsl"), entry));
    out
}

/// This grammar only selects whole literal sections. It neither parses
/// arithmetic nor rewrites function bodies; unknown/nested sections fail.
fn sections(source: &str, entry: usize) -> String {
    let mut out = String::with_capacity(source.len());
    let mut active = None;
    for line in source.lines() {
        if let Some(names) = line.strip_prefix("// @filter for ") {
            assert!(active.is_none(), "nested filter source section");
            let mut keep = false;
            for name in names.split(',') {
                let pass = match name {
                    // The legacy load remains in the complete independent
                    // reference module, never in a selected production entry.
                    "load" => usize::MAX,
                    "load_units" => 0,
                    "load_native" => 8,
                    "matrix" => 1,
                    "taps" => 2,
                    "short_taps" => 9,
                    "broadcast" => super::BROADCAST,
                    "halve" => 3,
                    "reconstruct" => 4,
                    "shadow" => 5,
                    "line" => 6,
                    "store" => 7,
                    _ => panic!("unknown filter source section: {name}"),
                };
                keep |= pass == entry;
            }
            active = Some(keep);
        } else if line == "// @filter end" {
            assert!(active.take().is_some(), "unmatched filter section end");
        } else {
            assert!(!line.starts_with("// @filter"), "unknown filter directive");
            if active.unwrap_or(true) {
                out.push_str(line);
                out.push('\n');
            }
        }
    }
    assert!(active.is_none(), "unclosed filter source section");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn section_selection_preserves_operations_and_rejects_unknown_structure() {
        let text = "header\n// @filter for load_units,matrix\nx = guard(a * b) + c;\n// @filter end\ntail\n";
        assert_eq!(sections(text, 0), "header\nx = guard(a * b) + c;\ntail\n");
        assert_eq!(sections(text, 2), "header\ntail\n");
        for bad in [
            "// @filter for typo\n// @filter end",
            "// @filter end",
            "// @filter for load",
            "// @filter for load\n// @filter for matrix\n// @filter end\n// @filter end",
            "// @filter else",
        ] {
            assert!(std::panic::catch_unwind(|| sections(bad, 0)).is_err());
        }
    }
    #[test]
    fn selected_filter_modules_contain_only_the_requested_entry_and_helpers() {
        for (entry, expected_entry) in ENTRIES.into_iter().enumerate() {
            let source = source(entry);
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
            let entries: Vec<_> = module
                .entry_points
                .iter()
                .filter(|ep| ep.stage == naga::ShaderStage::Fragment)
                .map(|ep| ep.name.as_str())
                .collect();
            assert_eq!(
                entries,
                [expected_entry],
                "per-pass module must omit unrelated entrypoints"
            );
            let has = |name: &str| {
                module
                    .functions
                    .iter()
                    .any(|(_, f)| f.name.as_deref() == Some(name))
            };
            assert_eq!(has("divide"), entry == 1);
            assert_eq!(has("pairwise_push"), matches!(entry, 2 | 6));
            assert_eq!(has("stored"), entry == 0);
            assert_eq!(has("mask"), matches!(entry, 0 | 8));
            assert_eq!(has("to_working_units"), matches!(entry, 0 | 8));
        }
    }

    #[test]
    fn selected_loads_reduce_actual_backend_code_without_changing_other_passes() {
        let bytes = |source: &str, entry: &str| {
            let module = naga::front::wgsl::parse_str(source).unwrap();
            let info = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap();
            // Match wgpu-hal Vulkan: selected-entry pruning happens before
            // SPIR-V emission. Raw write_vec alone overstates driver savings.
            let (module, info) = naga::back::pipeline_constants::process_overrides(
                &module,
                &info,
                Some((naga::ShaderStage::Fragment, entry)),
                &naga::back::PipelineConstants::default(),
            )
            .unwrap();
            let mut options = naga::back::spv::Options {
                lang_version: (1, 6),
                ..Default::default()
            };
            for (_, global) in module.global_variables.iter() {
                if let Some(binding) = &global.binding {
                    options.binding_map.insert(
                        *binding,
                        naga::back::spv::BindingInfo {
                            descriptor_set: binding.group,
                            binding: binding.binding,
                            binding_array_size: None,
                        },
                    );
                }
            }
            naga::back::spv::write_vec(
                &module,
                &info,
                &options,
                Some(&naga::back::spv::PipelineOptions {
                    shader_stage: naga::ShaderStage::Fragment,
                    entry_point: entry.to_owned(),
                }),
            )
            .unwrap()
            .len()
                * 4
        };
        for (index, entry) in ENTRIES.iter().enumerate() {
            let reference = if matches!(index, 0 | 8) {
                "fs_load"
            } else {
                entry
            };
            let old = bytes(super::super::SHADER, reference);
            let selected = bytes(&source(index), entry);
            if matches!(index, 0 | 8) {
                assert!(
                    selected * 10 < old * 8,
                    "{entry}: selected={selected} general={old}"
                );
            } else {
                assert_eq!(
                    selected, old,
                    "unused entry pruning is host-side only: {entry}"
                );
            }
        }
    }
}
