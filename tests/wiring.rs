//! Wiring checks that read the mixin sources from disk.
//!
//! They used to live inside `runtime.rs` and used `include_str!`, but `runtime.rs` is injected into Horizon as a
//! horizon-mixins *support module*, and the validator refuses `include!` / `include_str!` / `include_bytes!` /
//! `mod x;` / `#[path]` there ("support modules must be self-contained"). Integration tests are not part of the
//! injected source, so the checks work here.

use horizon_rust_optimizer::{ID, KEYS, VERSION};

const MANIFEST: &str = include_str!("../mixins/horizon_rust_optimizer/horizon-mixin.toml");
const KEY: &str = include_str!("../mixins/horizon_rust_optimizer/key.rs");
const CLICK: &str = include_str!("../mixins/horizon_rust_optimizer/click.rs");
const MESHER_HOOK: &str = include_str!("../mixins/horizon_rust_optimizer/mesher_hook.rs");
const RENDER_HOOK: &str = include_str!("../mixins/horizon_rust_optimizer/render_hook.rs");
const RUNTIME: &str = include_str!("../mixins/horizon_rust_optimizer/runtime.rs");

#[test]
fn every_version_string_agrees() {
    assert_eq!(env!("CARGO_PKG_VERSION"), VERSION);
    assert!(MANIFEST.contains(&format!("version = \"{VERSION}\"")), "horizon-mixin.toml has another version");
    assert!(MANIFEST.contains(&format!("id = \"{ID}\"")));
    for key in KEYS {
        assert!(!key[0].is_empty() && !key[1].is_empty() && key[2].starts_with("key.keyboard."), "{key:?}");
    }
}

#[test]
fn mixin_hooks_call_functions_that_exist() {
    // A typo would otherwise only show when Horizon itself is built.
    for (file, needles) in [
        (KEY, &["cycle_preset", "toggle_hud"][..]),
        (CLICK, &["m::click("][..]),
        (MESHER_HOOK, &["lod_for"][..]),
        (RENDER_HOOK, &["set_camera"][..]),
    ] {
        for needle in needles {
            assert!(file.contains(needle), "{needle}");
        }
    }
}

/// The validator in horizon-mixins rejects these in a support module; keep them out of `runtime.rs`.
#[test]
fn runtime_is_a_self_contained_support_module() {
    let file = syn_free_scan(RUNTIME);
    assert!(file.is_empty(), "runtime.rs must be self-contained, found: {file:?}");
}

fn syn_free_scan(src: &str) -> Vec<String> {
    let mut bad = Vec::new();
    for (n, line) in src.lines().enumerate() {
        let t = line.trim_start();
        if t.starts_with("//") {
            continue;
        }
        let external_mod = (t.starts_with("mod ") || t.starts_with("pub mod ")) && t.trim_end().ends_with(';');
        let path_attr = t.starts_with("#[path");
        let include = ["include!(", "include_str!(", "include_bytes!("].iter().any(|m| t.contains(m));
        if external_mod || path_attr || include {
            bad.push(format!("line {}: {}", n + 1, t));
        }
    }
    bad
}
