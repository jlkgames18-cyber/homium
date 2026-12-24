# Changelog

## 6.0.0

Performance / stability release for Windows (and Linux) builds: single-digit FPS and crashes.

Root cause: the pinned Horizon revision never draws what the optimizer builds (nothing reads `pipeline::latest()`),
yet v5.x ran its whole pipeline anyway: every meshed section was captured (18^3 blocks + light), culled, greedy-meshed,
packed, copied into CPU arenas and uploaded to the GPU, on the game's own mesher threads, plus a per-frame arena pass
on the render thread. Output that was never drawn, paid for with CPU time, hundreds of MiB of RAM / VRAM and a global lock.

* The mesher, tables and render hooks are idle (one atomic load) until the renderer consumes the plan
  (`pipeline::RENDERER_CONSUMES_PLAN`); developers can force the old pipeline with `HOMIUM_EXPERIMENTAL_PIPELINE=1`.
* `par`: helper threads come from one global budget (`cores - 1` for ALL callers) instead of `cores - 1` fresh OS threads
  per parallel call and per worker; jobs with fewer than 4 tasks never start a thread.
* GPU arena uploads are budgeted (2 MiB per frame and arena, in order) instead of one burst of thousands of `write_buffer` calls.
* HUD shows a "Standby" line while the pipeline is idle.
* CI: fixed the broken clone URL (`https://github.com{ORG}/...` -> `https://github.com/${ORG}/...`), pinned revisions are
  read from `compatibility.json`, the optimizer's tests run first, `incremental` is off for the shipped binary, audio +
  controllers are built in (Linux system packages installed), a debug / suspiciously small binary is never packaged,
  and the zip carries a README and (Windows) `Start-DX12/Vulkan/OpenGL.bat` launchers (`HORIZON_GRAPHICS_API`).

* CI (build fix): the `git init` + `git remote add` + `git fetch` steps could not run because the remote URL was missing the slash
  and the `$` (`https://github.com{ORG}/horizon.git` -> "URL rejected: Bad hostname", exit code 128). Clones now use `git init -b main`
  (no more `master` hints), retry three times, and the Rust cache is restored after the clone so its key sees the Cargo.lock files.
  `tools/horizon.py build` now runs `cargo build --release` (opt-level 3, thin LTO, 1 codegen unit) instead of the `fast` profile
  and the binary is read from `target/horizon-cargo/release/`. Added `.gitignore`, `rustfmt` + `clippy` for horizon-mixins'
  `rust-toolchain.toml`, long paths on Windows and `tools/pack_client.py` packaging.

## 5.2.0
Stability release: fixes the "1 FPS, then crash" behaviour reported in game.
Root causes found in 5.1.0 and fixed:
- Fixed (leak -> 1 FPS -> crash): sections that left the loaded area were never removed from the GPU arena. The resident set only grew, the per-frame draw-plan loop grew with it, the arena filled up to 16 pages of 64 MiB (+ 32 MiB index pages, twice) and the game ended out of memory. Sections beyond the render distance + 4 now leave the arena every frame (`pipeline::evict_candidates`), and the resident set is hard-capped (`MAX_RESIDENT = 9000`).
- Fixed (leak): with *Draw batching* OFF the mesher hook still built meshes and queued uploads that no frame ever flushed. The hook now does nothing while Draw batching is OFF, and the render hook releases the arena (CPU + GPU pages) as soon as it is OFF / the mod is switched off.
- Fixed (VRAM): arena pages are 16 MiB (vertex) / 8 MiB (index), at most 8 pages per arena (was 64 / 32 MiB x 16): one arena reserves at most 192 MiB. Mesh caches shrink from 16384 / 8192 to 2048 / 1024 sections.
- Fixed: `State::clear` (new block tables) kept the queued uploads of the old arena; it now starts from fresh arenas.
- New `guard` module (circuit breaker): 20 frames in a row slower than 250 ms while the optimizer holds meshes, or a panic in any hook, switch the optimizer off (safe mode = plain Horizon, memory released, F8 HUD shows why). Any click on the mod's settings page, or F9, tries again. All hooks (mesher, render, frame, block) run under `guard::run`, so a panic can no longer take down a mesher thread or the renderer.
- CI: new `.github/workflows/ci.yml` (tests in release + debug, `clippy -D warnings`, `.hnmod` bundle, and `stage` + `cargo check` of the modded pinned Horizon). The release workflow installs the Linux system packages.
- Tests: 52 -> 56 (breaker, panic safety, eviction / cap, bounded arena memory).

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
