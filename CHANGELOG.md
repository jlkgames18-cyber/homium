# Changelog

## 5.1.0
Build fixes (the mod did not build into Horizon at all before this release):
- Fixed: `E_MODULE: support modules must be self-contained` - `runtime.rs` used `include_str!` inside its test module and horizon-mixins rejects `include!` / `include_str!` / `include_bytes!` / `mod x;` / `#[path]` anywhere in a support module. Those checks moved to `tests/wiring.rs` (an integration test of the standalone crate); a test there keeps `runtime.rs` self-contained.
- Fixed: `E_UNSUPPORTED_CONTROL_FLOW` - RETURN hooks cannot be applied to `MeshTables::new` and `Mesher::mesh` (closures and `?` in the bodies). Both hooks are HEAD hooks on `Mesher::mesh` now: the block tables are configured lazily once per `MeshTables` instance, the section is handed to the pipeline before meshing (an all-air section just unloads its resident mesh).
- Fixed: `E_INVALID_BINDING` - the draw hook bound `&self.device`, `frame.camera` (fields are not allowed); it binds `&*self` and `frame` and reads the fields inside the helper.
- Fixed: `rayon` is not a dependency of `horizon-client-render` and horizon-mixins cannot add registry packages missing from Horizon's `Cargo.lock`. rayon is replaced by `runtime.rs::par` (std threads, dynamic work distribution, results in input order). The standalone crate no longer depends on rayon.
- Fixed: type error in the HUD hook (`native_frame_rate()` is `u32`, `hud_lines` takes `f32`).
- Tooling: `tools/horizon.py` works on Windows (no `fcntl`) and on Python < 3.11.4 (no `tarfile` `filter=`); new `--features` option (the CI builds with `audio,controllers`).
- CI: the packaging step looked for the binary under a `release` path but the build uses the `fast` profile; fixed. Added a test job (tests, clippy `-D warnings`, stage + `cargo check` of the modded Horizon, `.hnmod` bundle), Linux system packages, push / pull request triggers and workflow artifacts.
- Added: `assets/icon.jpg`, `registry/horizon_rust_optimizer.toml`, `.gitignore`.
- Tests: 49 -> 55 (`par` helpers + wiring checks).

## 5.0.0
- Added: presets (Quality / Balanced / Performance / Vanilla) on a button and the F9 key.
- Added: Adaptive LOD with a Target FPS option (`adaptive` module).
- Added: frame time statistics (average, 1 % low, worst) on the F8 HUD (`frame_log` module).
- Fixed: Distance LOD was never used by the automatic v4 mesher hook (always level 0); the camera section now drives it.
- Fixed: option values such as `False`, `0`, `off` were treated as ON.
- Fixed: wrong expectation in `greedy_keeps_different_blocks_apart_and_covers_every_face`.
- Fixed: all clippy warnings; CI runs clippy with `-D warnings`.
- Tests: 38 -> 49, including randomised comparisons against a naive reference and arena fuzzing.
- Tooling: CI workflow, `.gitignore`, version consistency checks in `tools/package.py`.

## 4.0.0
- Fluids and non-cubic blocks, GPU arena, automatic hooks (tables / mesher / block / draw).
