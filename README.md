# Horizon Rust Optimizer

A Sodium-style rendering helper written as a **native Horizon mod** (horizon-mixins) for
[Horizon](https://github.com/horizon-rust/horizon), the Rust rewrite of Minecraft.
مود تحسين أداء بلغة Rust لمحرك Horizon (يعتمد على horizon-mixins).

## What it contains / المحتويات

| Part | File |
|---|---|
| Parallel hidden-face / occlusion culling over 16x16x16 sections (rayon) | `runtime.rs` → `face_cull` |
| Fast AABB frustum culling from a view-projection matrix (glam) | `runtime.rs` → `frustum` |
| Facade used by the mesher: private rayon pool, honours the in-game options, feeds the HUD | `runtime.rs` → `engine` |
| In-game options page (Options > Mods) + HUD + key (F8) | `list.rs`, `settings.rs`, `click.rs`, `hud.rs`, `key.rs` |
| Render-loop hook (`native_frame`) | `frame.rs` |
| Mixin manifest (what Horizon reads) | `mixins/horizon_rust_optimizer/horizon-mixin.toml` |
| Pinned Horizon / horizon-mixins revisions | `compatibility.json` |

Options (Options > Mods > Horizon Rust Optimizer): Hidden face culling, Frustum culling,
Parallel processing, Statistics HUD. The HUD key defaults to F8.

## Use it from the mesher / camera code

```rust
use crate::game::horizon_rust_optimizer::{engine, face_cull::SectionJob, frustum::*, section::*};

// 1. which sections are inside the camera's view?
let frustum = Frustum::from_view_proj(proj * view, DepthRange::ZeroToOne);
let visible = engine::visible_sections(&frustum, &positions, &CullParams::new(camera_pos));

// 2. which faces of a section are really visible? (border faces use the neighbours)
let masks = engine::cull_faces(&jobs, &block_props);   // Vec<FaceMask>
let faces = masks[0].pack_faces(jobs[0].section);      // u32 per face: x,y,z,face,block id
```

`BlockProps` tells the culler which block ids are opaque (`set_opaque`) and which translucent
ones hide the face between two of themselves (`set_cull_same`).

## Build and test

```bash
cargo test --release        # 14 unit tests, no game needed
python3 tools/package.py    # target/horizon_rust_optimizer-1.0.0.hnmod (source-only bundle)
```

To build it into a custom Horizon executable follow the official native-mod flow:
`python3 tools/horizon.py stage|check|test|build --horizon ../horizon` (needs Linux, the pinned
Rust 1.95.0, and clones of `horizon` and `horizon-mixins` at the revisions in `compatibility.json`).

## Notes

* Native mods are compiled into the game: `rayon` and `glam` must be crates of Horizon's own
  workspace (`Cargo.lock` is the allow-list). If your Horizon revision lacks one of them, the
  staging step tells you which.
* The `horizon-mod-api` crate is for data `.hmod` mods; native mixin mods do not use it.
* The hook points inside the mesher itself change between Horizon versions, so the mesher/camera
  call sites are left to you (see the usage above); everything else is wired.

MIT licensed.
