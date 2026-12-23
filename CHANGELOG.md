# Changelog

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
