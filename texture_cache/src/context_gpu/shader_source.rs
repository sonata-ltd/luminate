//! Explicit feature sections, removed before WGSL validation/code generation.
//!
//! Overrides alone leave unreachable helper call graphs in Naga's emitted
//! SPIR-V. These typed predicates are the SAME captured capability bits
//! used to select the lazy pipelines. This is not a WGSL parser: only whole
//! lines carrying our closed directive grammar are interpreted. Every other
//! byte (including arithmetic and operation order) is copied unchanged.

pub(super) const SAMPLE_AUXILIARY: usize = 1 << 3;
pub(super) const SAMPLE_IDENTITY: usize = 1 << 4;
pub(super) const SAMPLE_CUBIC: usize = SAMPLE_IDENTITY + 1;
pub(super) const SAMPLE_VARIANTS: usize = SAMPLE_CUBIC + 1;
pub(crate) const SAMPLE_GENERAL: usize = SAMPLE_IDENTITY - 1;
pub(super) const COMPOSE_SCOPE_HISTORY: usize = 1 << 5;

pub(super) fn writes_mask(sample: usize) -> bool {
    sample != SAMPLE_CUBIC && sample & 1 != 0
}

#[derive(Clone, Copy)]
enum Feature {
    Warp,
    Projective,
    Decoded,
    Auxiliary,
    Identity,
    Cubic,
    Groups,
    Depth,
    Marker,
    Cuts,
    Single,
    ScopeHistory,
}

impl Feature {
    fn parse(name: &str) -> Self {
        match name {
            "sample_warp" => Self::Warp,
            "sample_projective" => Self::Projective,
            "sample_decoded" => Self::Decoded,
            "sample_auxiliary" => Self::Auxiliary,
            "sample_identity" => Self::Identity,
            "sample_cubic" => Self::Cubic,
            "compose_groups" => Self::Groups,
            "compose_depth" => Self::Depth,
            "compose_marker" => Self::Marker,
            "compose_cuts" => Self::Cuts,
            "compose_single" => Self::Single,
            "compose_scope_history" => Self::ScopeHistory,
            _ => panic!("unknown context shader feature: {name}"),
        }
    }

    fn enabled(self, sample: usize, compose: usize) -> bool {
        let bits = if sample == SAMPLE_CUBIC { 0 } else { sample };
        match self {
            Self::Cubic => sample == SAMPLE_CUBIC,
            Self::Warp => writes_mask(sample),
            Self::Projective => bits & 2 != 0,
            Self::Decoded => bits & 4 != 0,
            Self::Auxiliary => bits & SAMPLE_AUXILIARY != 0,
            Self::Identity => sample == SAMPLE_IDENTITY,
            Self::Groups => compose & 1 != 0,
            Self::Depth => compose & 2 != 0,
            Self::Marker => compose & 4 != 0,
            Self::Cuts => compose & 8 != 0,
            Self::Single => compose & 16 != 0,
            Self::ScopeHistory => compose & COMPOSE_SCOPE_HISTORY != 0,
        }
    }
}

pub(super) fn specialize(source: &str, sample: usize, compose: usize) -> String {
    assert!(
        sample < SAMPLE_VARIANTS
            && (compose < COMPOSE_SCOPE_HISTORY
                || compose < 2 * COMPOSE_SCOPE_HISTORY && compose & 1 != 0 && compose & 16 == 0),
        "invalid shader capabilities"
    );
    // (parent enabled, this condition, else already seen).
    let mut stack = Vec::<(bool, bool, bool)>::new();
    let mut enabled = true;
    let mut output = String::with_capacity(source.len());
    for line in source.split_inclusive('\n') {
        if let Some(directive) = line.trim().strip_prefix("// @context ") {
            if let Some(name) = directive.strip_prefix("if ") {
                let condition = Feature::parse(name).enabled(sample, compose);
                stack.push((enabled, condition, false));
                enabled &= condition;
            } else if directive == "else" {
                let (parent, condition, seen) = stack.last_mut().expect("unmatched shader else");
                assert!(!*seen, "duplicate shader else");
                *seen = true;
                enabled = *parent && !*condition;
            } else if directive == "end" {
                enabled = stack.pop().expect("unmatched shader end").0;
            } else {
                panic!("invalid context shader directive: {directive}");
            }
        } else if enabled {
            output.push_str(line);
        }
    }
    assert!(stack.is_empty(), "unterminated context shader section");
    output
}

pub(crate) fn source(sample: usize, compose: usize) -> String {
    specialize(
        &format!(
            "{}\n{}\n{}",
            super::SHADER,
            crate::blend::SHADER,
            include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/shader/divide.wgsl"
            ))
        ),
        sample,
        compose,
    )
}

#[cfg(test)]
mod tests {
    use super::{SAMPLE_AUXILIARY, SAMPLE_GENERAL, SAMPLE_VARIANTS, specialize};

    #[test]
    fn sections_preserve_literal_operations_and_validate_structure() {
        let source = "prefix\n// @context if sample_warp\nx = x * y + z;\n// @context if compose_groups\ng();\n// @context else\np();\n// @context end\n// @context else\na();\n// @context end\nsuffix";
        assert_eq!(
            specialize(source, 1, 1),
            "prefix\nx = x * y + z;\ng();\nsuffix"
        );
        assert_eq!(
            specialize(source, 1, 0),
            "prefix\nx = x * y + z;\np();\nsuffix"
        );
        assert_eq!(specialize(source, 0, 1), "prefix\na();\nsuffix");
        for bad in [
            "// @context if typo",
            "// @context end",
            "// @context else",
            "// @context if sample_warp",
            "// @context if sample_warp\n// @context else\n// @context else\n// @context end",
        ] {
            assert!(std::panic::catch_unwind(|| specialize(bad, 0, 0)).is_err());
        }
    }

    fn selected(sample: usize, compose: usize, entry: &str) -> (usize, Vec<String>) {
        let source = super::source(sample, compose);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        let constants = [
            ("SAMPLE_FEATURES".to_owned(), sample as f64),
            ("COMPOSE_FEATURES".to_owned(), compose as f64),
        ]
        .into_iter()
        .collect();
        let (module, info) = naga::back::pipeline_constants::process_overrides(
            &module,
            &info,
            Some((naga::ShaderStage::Fragment, entry)),
            &constants,
        )
        .unwrap();
        let mut options = naga::back::spv::Options::default();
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
        let words = naga::back::spv::write_vec(
            &module,
            &info,
            &options,
            Some(&naga::back::spv::PipelineOptions {
                shader_stage: naga::ShaderStage::Fragment,
                entry_point: entry.to_owned(),
            }),
        )
        .unwrap();
        (
            words.len(),
            module
                .functions
                .iter()
                .filter_map(|(_, f)| f.name.clone())
                .collect(),
        )
    }

    #[test]
    fn unused_shader_call_graphs_are_absent_before_driver_compilation() {
        let (general_s, names) = selected(SAMPLE_GENERAL, 15, "fs_sample");
        assert!(names.iter().any(|s| s == "sample_warp"));
        assert!(names.iter().any(|s| s == "divide"));
        assert!(names.iter().any(|s| s == "stored_byte"));
        let (affine, names) = selected(0, 15, "fs_sample");
        assert!(
            !names.iter().any(|s| s == "sample_warp"
                || s == "warp_reader_mask"
                || s == "divide"
                || s == "stored_byte"),
            "unused sample helpers retained: {names:?}"
        );
        assert!(affine < general_s);
        let (auxiliary, names) = selected(SAMPLE_AUXILIARY, 15, "fs_sample");
        assert!(names.iter().any(|s| s == "snapshot_minified"));
        assert!(names.iter().any(|s| s == "snapshot_area_sample"));
        let (_, names) = selected(0, 15, "fs_sample");
        assert!(!names.iter().any(|s| s.starts_with("snapshot_")));
        assert!(affine < auxiliary, "{affine} versus {auxiliary} words");
        let (general_c, names) = selected(3, 15, "fs_compose_exact");
        assert!(names.iter().any(|s| s == "grouped"));
        let (cut, names) = selected(3, 8, "fs_compose_exact");
        assert!(
            !names
                .iter()
                .any(|s| s == "grouped" || s == "grouped_add" || s == "in_front"),
            "unused compose helpers retained: {names:?}"
        );
        assert!(names.iter().any(|s| s == "cut"));
        let (whole, names) = selected(3, 0, "fs_compose_exact");
        assert!(!names.iter().any(|s| s == "cut"));
        assert!(whole < cut && cut < general_c);
    }

    #[test]
    fn single_plane_keeps_identity_and_removes_only_generic_fold_loops() {
        fn loops(block: &naga::Block) -> usize {
            block
                .iter()
                .map(|statement| match statement {
                    naga::Statement::Loop {
                        body, continuing, ..
                    } => 1 + loops(body) + loops(continuing),
                    naga::Statement::If { accept, reject, .. } => loops(accept) + loops(reject),
                    naga::Statement::Block(block) => loops(block),
                    naga::Statement::Switch { cases, .. } => {
                        cases.iter().map(|case| loops(&case.body)).sum()
                    }
                    _ => 0,
                })
                .sum()
        }
        let source = super::source(0, 24);
        let module = naga::front::wgsl::parse_str(&source).unwrap();
        let count = |name: &str| {
            let (_, function) = module
                .functions
                .iter()
                .find(|(_, f)| f.name.as_deref() == Some(name))
                .unwrap();
            loops(&function.body)
        };
        assert_eq!(
            [
                count("whole"),
                count("cut"),
                count("sole_element"),
                count("fold_add")
            ],
            [0, 2, 1, 1]
        );
        let (_, names) = selected(0, 24, "fs_compose_exact");
        assert!(names.iter().any(|name| name == "identity_bytes"));
        assert!(names.iter().any(|name| name == "single_coverage"));
        assert!(!names.iter().any(|name| name == "cut" || name == "fold_add"));
    }

    #[test]
    fn ordinary_grouped_program_has_no_scoped_history_binding_or_fold() {
        for ordinary in (1..16).step_by(2) {
            let original = super::source(0, ordinary);
            assert!(!original.contains("scope_outside"));
            assert!(!original.contains("add_opening_underlay"));
            let scoped = super::source(0, ordinary | super::COMPOSE_SCOPE_HISTORY);
            assert!(scoped.contains("@group(2) @binding(0) var scope_outside"));
            assert!(scoped.contains("add_opening_underlay"));
        }
    }

    #[test]
    fn every_typed_shader_combination_validates() {
        for sample in 0..SAMPLE_VARIANTS {
            for compose in (0..32).chain((33..48).step_by(2)) {
                let source = super::source(sample, compose);
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
                    panic!("{sample}/{compose}: {}", e.emit_to_string(&source))
                });
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("{sample}/{compose}: {}", e.emit_to_string(&source)));
            }
        }
    }
}
