# Horizon Rust Optimizer

A Sodium-style rendering helper written as a **native Horizon mod** (horizon-mixins) for
[Horizon](https://github.com/horizon-rust/horizon), the Rust rewrite of Minecraft.
مود تحسين أداء بلغة Rust لمحرك Horizon (يعتمد على horizon-mixins).

## What it contains / المحتويات

| Part | File |
|---|---|
| Parallel hidden-face / occlusion culling over 16x16x16 sections (rayon) | `runtime.rs` → `face_cull` |
| Fast AABB frustum culling from a view-projection matrix (glam) | `runtime.rs` → `frustum` |
| **v2** Parallel greedy meshing: coplanar faces of one block + light become one quad (16x16x16 sections, rayon) | `runtime.rs` → `greedy_mesh` |
| **v2** Bit-packed vertices: one `u64` per vertex, 16-bit indices, camera-relative section offsets, WGSL decoder | `runtime.rs` → `vertex_pack` |
| **v2** Chunk mesh cache: position + version + mode → mesh (LRU, invalidated on block edits) | `runtime.rs` → `mesh_cache` |
| **v3** Smooth lighting: per-corner light + vertex AO (2 bits, packed in the `u64` vertex, decoded by `WGSL_UNPACK`), AO-aware triangle diagonal | `runtime.rs` → `greedy_mesh` (`face_shade`), `vertex_pack` |
| **v3** Distance LOD: sections beyond the player's distance are meshed on a 2x2x2 / 4x4x4 / 8x8x8 grid (far fewer triangles) | `runtime.rs` → `lod_mesher` |
| **v3** Draw batching: Opaque / Translucent split, front-to-back / back-to-front sorting, one multi-draw indirect batch per material | `runtime.rs` → `draw_batcher` |
| Facade used by the mesher: private rayon pool, honours the in-game options, feeds the HUD | `runtime.rs` → `engine` |
| **v4** Fluids and non-cubic blocks: water / lava levels with smooth corner heights, cross plants, slabs, stairs, fences; own mesh, never greedy-merged, never hide solid faces | `runtime.rs` → `special_blocks` |
| **v4** GPU arena: vertex / index sub-allocation inside a few big wgpu pages, ring-delayed reuse | `runtime.rs` → `gpu_arena` |
| **v4** Automatic wiring: tables / mesher / block-update / render hooks, resident meshes, per-frame draw plan | `runtime.rs` → `pipeline`, `tables_hook.rs`, `mesher_hook.rs`, `block_hook.rs`, `render_hook.rs`, `bridge.rs` |
| In-game options page (Options > Mods) + HUD + key (F8) | `list.rs`, `settings.rs`, `click.rs`, `hud.rs`, `key.rs` |
| Render-loop hook (`native_frame`) | `frame.rs` |
| Mixin manifest (what Horizon reads) | `mixins/horizon_rust_optimizer/horizon-mixin.toml` |
| Pinned Horizon / horizon-mixins revisions | `compatibility.json` |

Options (Options > Mods > Horizon Rust Optimizer): **Adaptive LOD** (v5), **Target FPS** (v5), **Preset** (v5), Hidden face culling, Frustum culling,
Parallel processing, Statistics HUD, Greedy meshing, Mesh caching, **Smooth lighting**,
**Distance LOD**, **Draw batching**, **Special block optimization** (v4), and the **LOD distance** button (4 / 6 / 8 / 12 / 16 / 24 / 32 chunks, default 12).
Mesher mode = Greedy meshing (if ON) > Face culling (if ON) > Vanilla. The HUD key defaults to F8, the preset key (v5) to F9.

### What's new in v3

* **Smooth lighting / AO** - every face corner looks at its 3 neighbours (two sides + diagonal) next to the
  cell in front of the face: AO level 0..3 (2 bits, vertex bits 54..56) and the averaged sky/block light.
  Faces shaded alike still merge in the greedy mesher; differently shaded cells stay 1x1 and the quad
  diagonal follows the AO (no anisotropy artefacts). Shader: `v.ao`, `ao_factor(v.ao)`.
  Diagonal sections are not available to the mesher, such samples count as open air.
* **Distance LOD** - `engine::lod_level(section, camera_section)` gives a level per section
  (0 = full; +1 level every *LOD distance* chunks, max 3). Set it in `MeshJob::lod`. The level is part of the
  mesh-cache key, so a section is re-meshed only when its level changes. LOD meshes use the same
  packed vertex format and shader.
* **Draw batching** - `engine::plan_draws(camera, &[(pos, mesh)], &block_props)` returns a `BatchPlan`:
  per material (`opaque`, `translucent`) one vertex buffer, one index buffer (16-bit when possible, `base_vertex`
  does the rest), a buffer of `DrawIndexedIndirect` commands (`command_bytes()`, wgpu `INDIRECT` usage) and
  camera-relative origins (`origin_bytes()`, read with `first_instance` / `instance_index`).
  Use `multi_draw_indexed_indirect` (`MULTI_DRAW_INDIRECT`, `INDIRECT_FIRST_INSTANCE`); without those features
  loop over the commands, the data is the same.
* **F8 HUD** - new lines: option states, polygons saved vs. vanilla (triangles), draw calls with the % batching
  saves, and the number of LOD sections.

### What's new in v4

* **Automatic wiring** - `horizon-mixin.toml` now hooks Horizon's real code, nothing is left to merge by hand:

  | Hook | Target | Calls |
  |---|---|---|
  | `tables` (RETURN) | `horizon_client_render::mesher::MeshTables::new` | `pipeline::configure_tables`: opacity, "hides its twin", fluid blocks + level |
  | `mesher` (RETURN) | `horizon_client_render::mesher::Mesher::mesh` | `pipeline::on_section_meshed`: cull + greedy + special blocks, then into the GPU arena |
  | `block` (HEAD) | `horizon_client::game::remote::Game::set_block` | `pipeline::on_block_changed` (`on_block_changed`) |
  | `draw` (HEAD) | `horizon_client_render::gfx::Renderer::draw_frame` | `pipeline::begin_frame`: creates arena pages, `queue.write_buffer`, publishes `pipeline::latest()` |

  The runtime is injected into `horizon-client-render` (`pub mod horizon_rust_optimizer`, where the mesher and the
  renderer live); `bridge.rs` re-exports it as `crate::game::horizon_rust_optimizer` for the F8 / options hooks, so
  there is ONE set of options, caches and counters. `compatibility.json` pins the hashes of every hooked file.
  The mesher hook leaves Horizon's own mesh untouched and shadows it; `pipeline::latest()` is the `FramePlan`
  (the arena form of `BatchPlan`: indirect commands + camera-relative origins per page pair) for a draw pass that reads
  the arena buffers. `engine::plan_draws_all` gives the same data as one concatenated `BatchPlan`.
* **Special blocks** - `special_blocks::SpecialRegistry` maps block ids to a `Shape` (`Fluid { family, level }`, `Cross`,
  `Slab`, `Stairs`, `Fence`; `classify(name, props)` does it by registry name). `strip()` makes them air for face culling,
  greedy meshing and LOD, so they are never merged and never hide the faces of the solid blocks behind them
  (`apply_to_props` also marks them non-opaque). Their own mesh uses 1/16-block positions (`special_blocks::WGSL_UNPACK`),
  smooth vertex light, vanilla fluid corner heights (a fluid above = full height, neighbours averaged, sources weigh x10),
  fence arms towards fences / solid blocks, non-overlapping stair boxes. Far LOD sections keep only their fluids.
  `engine::build_all(jobs, props, registry)` returns `SectionMeshes { terrain, special }`; the special meshes have their own
  position-keyed cache that is invalidated with `on_block_changed`.
* **GPU arena** - `gpu_arena::Arena` hands out (page, offset) inside 64 MiB vertex / 32 MiB index pages and queues the
  uploads (`flush(&mut impl GpuBackend)`); freed ranges are reused only `FRAMES_IN_FLIGHT` (3) frames later, free ranges
  are coalesced, a full arena returns `None` (the vanilla path simply keeps drawing that section). No per-frame
  buffer creation / destruction, so no allocation hitches when flying across chunks.
* **F8 / options** - new option *Special block optimization* (OFF = special blocks are meshed like plain blocks), a
  `Special blocks: ON | quads: N` line and a `GPU arena: used/reserved MiB (%)` gauge (green, yellow > 75 %, red > 90 %).
* Package: `python3 tools/package.py` -> `target/horizon_rust_optimizer-6.0.0.hnmod`.

### What's new in v5

* **Presets** - one button (Options > Mods > *Preset*) or the **F9** key cycles `Quality -> Balanced -> Performance -> Vanilla`
  (`presets::PRESETS`). A preset sets every option (never the HUD) and the LOD distance in one go; the button shows
  `Custom` once you change anything by hand. *Vanilla* switches every optimization off so you can compare with the game
  without the mod.
* **Adaptive LOD** (OFF by default, ON in *Performance*) - `adaptive::Controller` looks at the smoothed frame time every
  90 frames; slower than the *Target FPS* by 10 % lowers the LOD distance one step (4 / 6 / 8 / 12 / 16 / 24 / 32), faster
  by 30 % raises it again, with a cool-down so the meshes are not rebuilt all the time. It never goes above the distance
  you chose. The pure rule is `adaptive::decide`.
* **The LOD really is wired in now** - v4's automatic mesher hook always meshed at level 0. The render hook publishes the
  camera section (`pipeline::set_camera`), the mesher hook asks `pipeline::lod_for(pos)`.
* **Frame time statistics** - `frame_log` keeps the last 240 frames: the F8 HUD shows average FPS, the **1 % low** and the worst
  frame, plus an *Adaptive LOD* line and the active preset in the title.
* **Settings are parsed forgivingly** - `True`, `1`, `on`, `yes` / `False`, `0`, `off`, `no` in any case (v4 only knew
  the exact text `false`, so `False` or `0` silently meant ON). Options that are OFF by default (Adaptive LOD) are
  honoured when the settings file has no entry.
* **Fixes** - the wrong expectation of `greedy_keeps_different_blocks_apart_and_covers_every_face` (the second block was
  not opaque in the test, so 85 quads were correct), the never used `TERRAIN_OPAQUE` constant, clippy findings
  (`-D warnings` is clean), `package.py` now refuses a bundle whose `Cargo.toml`, `horizon-mixin.toml` and `runtime.rs`
  versions differ.
* **Tests** - 49 tests (v4: 38). New randomised tests compare the culler and the greedy mesher with a naive reference on
  hundreds of random sections (exact coverage, no overlap, no mixed blocks, sequential == parallel), check LOD meshes
  stay inside the section, packed meshes have valid indices, and fuzz the GPU arena (no overlapping ranges ever). A test
  also checks that every version string agrees and that the mixin hook files call functions that exist.
* **CI** - `.github/workflows/ci.yml` runs the tests (release and debug), `clippy -D warnings` and builds the `.hnmod`.

### What's new in v6.0 (Windows FPS + crash fix)

Horizon (pinned revision) does not draw the meshes the optimizer builds, but v5.x built them anyway: a second
meshing pass for every section on the game's mesher threads, CPU arenas, per-frame GPU uploads. That was the cause of
single-digit FPS and out-of-memory crashes. v6.0 keeps the hooks but they are idle (one atomic load) until the renderer
consumes the plan; the parallel helper uses one global thread budget; arena uploads are budgeted per frame.
`HOMIUM_EXPERIMENTAL_PIPELINE=1` re-enables the old pipeline for development. Details in `CHANGELOG.md`.
(الإصدار 6.0: إصلاح الفريمات المنخفضة والكراش على ويندوز - التفاصيل في CHANGELOG.md)

### What's new in v5.2 (stability)

* **No more "1 FPS, then crash"** - the GPU arena used to keep every section it ever received (nothing was freed when chunks left the loaded area), so memory and the per-frame loop grew until the game froze and ran out of memory. Far sections are now evicted every frame, the resident set is capped and the arena pages are much smaller (<= 192 MiB per arena).
* **Circuit breaker** - if frames stay slower than 250 ms for 20 frames in a row, or any hook panics, the optimizer pauses itself (plain Horizon keeps running). The F8 HUD shows `SAFE MODE`; click any option or press **F9** to retry.
* **Draw batching OFF now really means off** - no meshes are built, no memory is queued, the arena is released.
* **CI** - `ci.yml` runs tests, clippy and stages + checks the mod on the pinned Horizon on every push.

## Use it from the mesher / camera code

```rust
use crate::game::horizon_rust_optimizer::{engine, face_cull::SectionJob, frustum::*, section::*};

// 1. which sections are inside the camera's view?
let frustum = Frustum::from_view_proj(proj * view, DepthRange::ZeroToOne);
let visible = engine::visible_sections(&frustum, &positions, &CullParams::new(camera_pos));

// 2. which faces of a section are really visible? (border faces use the neighbours)
let masks = engine::cull_faces(&jobs, &block_props);   // Vec<FaceMask>
let faces = masks[0].pack_faces(jobs[0].section);      // u32 per face: x,y,z,face,block id

// 3. v2: one call = cull + greedy merge + bit-pack + cache (honours the options)
let meshes = engine::build_meshes(&mesh_jobs, &block_props);   // Vec<Arc<PackedMesh>>
// v3: set `MeshJob::lod = engine::lod_level(section_pos, camera_section)` per job first, then
let plan = engine::plan_draws(camera_pos, &visible_meshes, &block_props);  // BatchPlan: opaque + translucent
// upload: mesh.vertex_bytes() (VertexFormat::Uint32x2), mesh.index_bytes() (Uint16 when mesh.indices.is_u16())
// shader: vertex_pack::WGSL_UNPACK + vertex_pack::section_offset(pos, camera) as the camera-relative origin
engine::on_block_changed([x, y, z]);                           // block break / place -> rebuild only that chunk
```

Frustum culling supports `DepthRange::ReversedZ` (Horizon's camera) next to the standard ranges.

`BlockProps` tells the culler which block ids are opaque (`set_opaque`) and which translucent
ones hide the face between two of themselves (`set_cull_same`).

## Build and test

```bash
cargo test --release        # 49 unit + randomised tests, no game needed
cargo clippy --release --all-targets -- -D warnings
python3 tools/package.py    # target/horizon_rust_optimizer-6.0.0.hnmod (source-only bundle)
```

To build it into a custom Horizon executable follow the official native-mod flow:
`python3 tools/horizon.py stage|check|test|build --horizon ../horizon` (needs Linux, the pinned
Rust 1.95.0, and clones of `horizon` and `horizon-mixins` at the revisions in `compatibility.json`).

## Notes

* Native mods are compiled into the game: `rayon` and `glam` must be crates of Horizon's own
  workspace (`Cargo.lock` is the allow-list). If your Horizon revision lacks one of them, the
  staging step tells you which.
* The `horizon-mod-api` crate is for data `.hmod` mods; native mixin mods do not use it.
* The v4 hooks target functions of the pinned Horizon revision (`compatibility.json`); on another revision the
  planner refuses the bundle instead of guessing. The standalone crate is compiled and tested (v5: 49 tests, debug + release, clippy clean). The hook files can only be
  compiled together with Horizon: run `python3 tools/horizon.py check` first (needs the pinned Horizon / horizon-mixins checkouts).
* Only fluid blocks are registered automatically (from the mesher's block facts); stairs, slabs, fences and plants
  are registered with `pipeline::register_shape(id, special_blocks::classify(name, props)?)`.
* The mesher hook shadows Horizon's own mesh and publishes the arena draw plan; replacing Horizon's terrain draw pass with
  the arena buffers needs a pipeline that matches its atlas / light bind groups, which stays Horizon's.

MIT licensed.
