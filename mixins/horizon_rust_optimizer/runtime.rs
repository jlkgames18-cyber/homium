// Horizon Rust Optimizer: a Sodium-style rendering helper for Horizon (Minecraft in Rust).
//
// This one file is BOTH the standalone Cargo library (`cargo test` runs the tests at the bottom
// without the game) and the module horizon-mixins injects as `crate::game::horizon_rust_optimizer`.
// horizon-mixins rules: only plain `//` comments here (no `//!`, no `#![..]`), no `mod x;` files.
//
// Layout:
//   section   16x16x16 chunk sections, faces, neighbours, block opacity table
//   face_cull parallel hidden-face / occlusion culling (rayon)
//   frustum   fast AABB-vs-frustum culling (glam; ZeroToOne, MinusOneToOne and ReversedZ depth)
//   greedy_mesh  parallel greedy meshing: coplanar faces of one block + light become one quad;
//                v3 smooth lighting: per-corner light + vertex AO (faces shaded alike still merge)
//   vertex_pack  one u64 per vertex (bit-packed, incl. 2-bit AO) + 16-bit indices + camera-relative offsets
//   mesh_cache   position + version + mode -> finished mesh, LRU, invalidated on block edits
//   lod_mesher   v3: far sections meshed on a coarser grid (2x2x2 / 4x4x4 / 8x8x8 blocks per cell)
//   draw_batcher v3: Opaque / Translucent split + one multi-draw indirect batch per material
//   config    the ON/OFF options shown in Options > Mods
//   stats     per-frame counters shown on the HUD
//   engine    the facade the mixin hooks and the mesher call (dedicated rayon pool, honours the options)

use glam::{Mat4, Vec3, Vec4};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8, Ordering};
use std::time::Duration;

pub const ID: &str = "horizon_rust_optimizer";
pub const NAME: &str = "Horizon Rust Optimizer";
pub const VERSION: &str = "3.0.0";
pub const DESCRIPTION: &str =
    "Parallel face culling, greedy meshing, smooth lighting + AO, distance LOD, draw batching, mesh caching, packed vertices and frustum culling.";
pub const AUTHOR: &str = "Horizon Rust Optimizer contributors";

// The mod's keys, as Options > Mods lists them: name, label, default key.
pub const KEYS: &[[&str; 3]] = &[["toggle_hud", "Toggle optimizer HUD", "key.keyboard.f8"]];

// ---------------------------------------------------------------------------------------------
// Chunk sections
// ---------------------------------------------------------------------------------------------
pub mod section {
    pub const SIZE: usize = 16;
    pub const AREA: usize = SIZE * SIZE;
    pub const VOLUME: usize = SIZE * SIZE * SIZE;

    pub type BlockId = u16;
    pub const AIR: BlockId = 0;

    // Blocks are stored Y-major: index = y * 256 + z * 16 + x.
    #[inline(always)]
    pub const fn index(x: usize, y: usize, z: usize) -> usize {
        (y << 8) | (z << 4) | x
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Section {
        blocks: Box<[BlockId]>,
    }

    impl Section {
        pub fn filled(id: BlockId) -> Self {
            Self { blocks: vec![id; VOLUME].into_boxed_slice() }
        }

        pub fn empty() -> Self {
            Self::filled(AIR)
        }

        // None unless exactly 4096 blocks are given.
        pub fn from_blocks(blocks: Vec<BlockId>) -> Option<Self> {
            (blocks.len() == VOLUME).then(|| Self { blocks: blocks.into_boxed_slice() })
        }

        #[inline(always)]
        pub fn get(&self, x: usize, y: usize, z: usize) -> BlockId {
            self.blocks[index(x, y, z)]
        }

        pub fn set(&mut self, x: usize, y: usize, z: usize, id: BlockId) {
            self.blocks[index(x, y, z)] = id;
        }

        #[inline(always)]
        pub fn blocks(&self) -> &[BlockId] {
            &self.blocks
        }

        // Some(id) when every block is the same.
        pub fn uniform(&self) -> Option<BlockId> {
            let first = self.blocks[0];
            self.blocks.iter().all(|&b| b == first).then_some(first)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum Face {
        NegX = 0,
        PosX = 1,
        NegY = 2,
        PosY = 3,
        NegZ = 4,
        PosZ = 5,
    }

    impl Face {
        pub const ALL: [Face; 6] =
            [Face::NegX, Face::PosX, Face::NegY, Face::PosY, Face::NegZ, Face::PosZ];

        pub const fn offset(self) -> [i32; 3] {
            match self {
                Face::NegX => [-1, 0, 0],
                Face::PosX => [1, 0, 0],
                Face::NegY => [0, -1, 0],
                Face::PosY => [0, 1, 0],
                Face::NegZ => [0, 0, -1],
                Face::PosZ => [0, 0, 1],
            }
        }

        pub const fn bit(self) -> u8 {
            1 << (self as u8)
        }
    }

    // The six sections touching this one, indexed by the Face that points at them.
    // A missing neighbour is unknown: its border faces are kept (never wrongly hidden).
    #[derive(Clone, Copy, Default)]
    pub struct Neighbors<'a> {
        faces: [Option<&'a Section>; 6],
    }

    impl<'a> Neighbors<'a> {
        pub fn with(mut self, face: Face, section: &'a Section) -> Self {
            self.faces[face as usize] = Some(section);
            self
        }

        #[inline(always)]
        pub fn get(&self, face: Face) -> Option<&'a Section> {
            self.faces[face as usize]
        }
    }

    // Which block ids hide the faces behind them. 65536 ids as two bitsets.
    #[derive(Clone)]
    pub struct BlockProps {
        opaque: Box<[u64]>,
        cull_same: Box<[u64]>,
    }

    const WORDS: usize = 65536 / 64;

    impl Default for BlockProps {
        fn default() -> Self {
            Self::new()
        }
    }

    impl BlockProps {
        pub fn new() -> Self {
            Self { opaque: vec![0; WORDS].into_boxed_slice(), cull_same: vec![0; WORDS].into_boxed_slice() }
        }

        pub fn with_opaque(ids: impl IntoIterator<Item = BlockId>) -> Self {
            let mut props = Self::new();
            for id in ids {
                props.set_opaque(id, true);
            }
            props
        }

        // Air is never opaque.
        pub fn set_opaque(&mut self, id: BlockId, on: bool) {
            if id != AIR {
                Self::put(&mut self.opaque, id, on);
            }
        }

        // Translucent blocks (glass, water, leaves...) that hide the shared face between two of themselves.
        pub fn set_cull_same(&mut self, id: BlockId, on: bool) {
            if id != AIR {
                Self::put(&mut self.cull_same, id, on);
            }
        }

        #[inline(always)]
        pub fn is_opaque(&self, id: BlockId) -> bool {
            self.opaque[(id >> 6) as usize] >> (id & 63) & 1 != 0
        }

        #[inline(always)]
        pub fn hides_same(&self, id: BlockId) -> bool {
            self.cull_same[(id >> 6) as usize] >> (id & 63) & 1 != 0
        }

        fn put(set: &mut [u64], id: BlockId, on: bool) {
            let (word, bit) = ((id >> 6) as usize, 1u64 << (id & 63));
            if on {
                set[word] |= bit;
            } else {
                set[word] &= !bit;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Parallel hidden-face / occlusion culling
// ---------------------------------------------------------------------------------------------
pub mod face_cull {
    use super::section::{index, BlockId, BlockProps, Face, Neighbors, Section, AIR, AREA, SIZE, VOLUME};
    use rayon::prelude::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Execution {
        Sequential,
        // The 16 horizontal layers of a section are meshed in parallel.
        Parallel,
    }

    // One byte per block: bit n set means that block's Face n must be drawn.
    #[derive(Clone, Debug)]
    pub struct FaceMask {
        bits: Box<[u8]>,
        // Non-air blocks of the section.
        pub blocks: u32,
        // Faces that survive culling.
        pub visible_faces: u32,
    }

    impl FaceMask {
        pub fn empty() -> Self {
            Self { bits: vec![0; VOLUME].into_boxed_slice(), blocks: 0, visible_faces: 0 }
        }

        // The vanilla result: every face of every non-air block (used when culling is switched off).
        pub fn all_visible(section: &Section) -> Self {
            let mut mask = Self::empty();
            for (bit, &id) in mask.bits.iter_mut().zip(section.blocks()) {
                if id != AIR {
                    *bit = 0b11_1111;
                    mask.blocks += 1;
                }
            }
            mask.visible_faces = mask.blocks * 6;
            mask
        }

        pub fn faces_at(&self, x: usize, y: usize, z: usize) -> u8 {
            self.bits[index(x, y, z)]
        }

        pub fn bits(&self) -> &[u8] {
            &self.bits
        }

        pub fn is_empty(&self) -> bool {
            self.visible_faces == 0
        }

        pub fn possible_faces(&self) -> u32 {
            self.blocks * 6
        }

        pub fn hidden_faces(&self) -> u32 {
            self.possible_faces() - self.visible_faces
        }

        // Vertices / indices the GPU gets for this section (one quad per face).
        pub fn vertex_count(&self) -> u32 {
            self.visible_faces * 4
        }

        pub fn index_count(&self) -> u32 {
            self.visible_faces * 6
        }

        // One u32 per visible face: x 0..4, y 4..8, z 8..12, face 12..16, block id 16..32.
        pub fn pack_faces(&self, section: &Section) -> Vec<u32> {
            let mut out = Vec::with_capacity(self.visible_faces as usize);
            for (i, &bits) in self.bits.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let (x, z, y) = ((i & 15) as u32, ((i >> 4) & 15) as u32, (i >> 8) as u32);
                let id = section.blocks()[i] as u32;
                for face in Face::ALL {
                    if bits & face.bit() != 0 {
                        out.push(x | y << 4 | z << 8 | (face as u32) << 12 | id << 16);
                    }
                }
            }
            out
        }
    }

    // The block next to (x, y, z) in direction `face`; None when it lies in a section we don't have.
    #[inline(always)]
    fn neighbor_block(section: &Section, nb: &Neighbors<'_>, face: Face, x: usize, y: usize, z: usize) -> Option<BlockId> {
        let [dx, dy, dz] = face.offset();
        let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
        let size = SIZE as i32;
        if (0..size).contains(&nx) && (0..size).contains(&ny) && (0..size).contains(&nz) {
            Some(section.blocks()[index(nx as usize, ny as usize, nz as usize)])
        } else {
            let other = nb.get(face)?;
            let wrap = |v: i32| v.rem_euclid(size) as usize;
            Some(other.blocks()[index(wrap(nx), wrap(ny), wrap(nz))])
        }
    }

    // The visible-face bits of one block.
    #[inline(always)]
    fn block_faces(section: &Section, nb: &Neighbors<'_>, props: &BlockProps, x: usize, y: usize, z: usize, id: BlockId) -> u8 {
        let mut bits = 0u8;
        for face in Face::ALL {
            let hidden = match neighbor_block(section, nb, face, x, y, z) {
                Some(other) => props.is_opaque(other) || (other == id && props.hides_same(id)),
                None => false,
            };
            if !hidden {
                bits |= face.bit();
            }
        }
        bits
    }

    // Fills one horizontal layer (256 bytes); returns (non-air blocks, visible faces).
    fn mask_layer(section: &Section, nb: &Neighbors<'_>, props: &BlockProps, y: usize, out: &mut [u8]) -> (u32, u32) {
        let (mut blocks, mut faces) = (0u32, 0u32);
        for z in 0..SIZE {
            for x in 0..SIZE {
                let id = section.blocks()[index(x, y, z)];
                if id == AIR {
                    out[z * SIZE + x] = 0;
                    continue;
                }
                let bits = block_faces(section, nb, props, x, y, z, id);
                out[z * SIZE + x] = bits;
                blocks += 1;
                faces += bits.count_ones();
            }
        }
        (blocks, faces)
    }

    pub fn compute_mask(section: &Section, nb: &Neighbors<'_>, props: &BlockProps, execution: Execution) -> FaceMask {
        // Nothing to draw in an all-air section.
        if section.uniform() == Some(AIR) {
            return FaceMask::empty();
        }
        let mut mask = FaceMask::empty();
        let (blocks, faces) = match execution {
            Execution::Sequential => mask
                .bits
                .chunks_mut(AREA)
                .enumerate()
                .map(|(y, layer)| mask_layer(section, nb, props, y, layer))
                .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1)),
            Execution::Parallel => mask
                .bits
                .par_chunks_mut(AREA)
                .enumerate()
                .map(|(y, layer)| mask_layer(section, nb, props, y, layer))
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1)),
        };
        mask.blocks = blocks;
        mask.visible_faces = faces;
        mask
    }

    // One section to mesh plus the neighbours that decide its border faces.
    pub struct SectionJob<'a> {
        pub pos: [i32; 3],
        pub section: &'a Section,
        pub neighbors: Neighbors<'a>,
    }

    // Many sections at once: one rayon task per section (the best split when a whole view is remeshed).
    pub fn cull_sections(jobs: &[SectionJob<'_>], props: &BlockProps) -> Vec<FaceMask> {
        jobs.par_iter()
            .map(|job| compute_mask(job.section, &job.neighbors, props, Execution::Sequential))
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Frustum culling
// ---------------------------------------------------------------------------------------------
pub mod frustum {
    use super::{Mat4, ParallelIterator, Vec3, Vec4};
    use rayon::prelude::*;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Aabb {
        pub min: Vec3,
        pub max: Vec3,
    }

    impl Aabb {
        pub fn new(min: Vec3, max: Vec3) -> Self {
            Self { min, max }
        }

        // The world-space box of the section at section coordinates `pos`.
        pub fn from_section(pos: [i32; 3]) -> Self {
            let min = Vec3::new(pos[0] as f32, pos[1] as f32, pos[2] as f32) * 16.0;
            Self { min, max: min + Vec3::splat(16.0) }
        }

        pub fn translated(self, by: Vec3) -> Self {
            Self { min: self.min + by, max: self.max + by }
        }
    }

    // Depth range of the projection matrix: wgpu/Vulkan/D3D use 0..1, OpenGL -1..1.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DepthRange {
        ZeroToOne,
        MinusOneToOne,
        // Reversed-Z (near = 1, far = 0), as Horizon's camera uses; works with an infinite far plane.
        ReversedZ,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Intersection {
        Outside,
        Intersecting,
        Inside,
    }

    // Six normalised planes (xyz = inward normal, w = distance): left, right, bottom, top, near, far.
    #[derive(Clone, Copy, Debug)]
    pub struct Frustum {
        planes: [Vec4; 6],
    }

    impl Frustum {
        // Gribb-Hartmann plane extraction from projection * view.
        pub fn from_view_proj(view_proj: Mat4, depth: DepthRange) -> Self {
            let (r0, r1, r2, r3) = (view_proj.row(0), view_proj.row(1), view_proj.row(2), view_proj.row(3));
            let (near, far) = match depth {
                DepthRange::ZeroToOne => (r2, r3 - r2),
                DepthRange::MinusOneToOne => (r3 + r2, r3 - r2),
                DepthRange::ReversedZ => (r3 - r2, r2),
            };
            let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, near, far];
            let planes = raw.map(|p| {
                let len = p.truncate().length();
                if len > f32::EPSILON { p / len } else { p }
            });
            Self { planes }
        }

        #[inline]
        pub fn test_aabb(&self, aabb: &Aabb) -> Intersection {
            let mut result = Intersection::Inside;
            for plane in &self.planes {
                let n = plane.truncate();
                let positive = n.cmpge(Vec3::ZERO);
                // The corner furthest along the normal, and the one furthest against it.
                let far_corner = Vec3::select(positive, aabb.max, aabb.min);
                if n.dot(far_corner) + plane.w < 0.0 {
                    return Intersection::Outside;
                }
                let near_corner = Vec3::select(positive, aabb.min, aabb.max);
                if n.dot(near_corner) + plane.w < 0.0 {
                    result = Intersection::Intersecting;
                }
            }
            result
        }

        #[inline]
        pub fn is_visible(&self, aabb: &Aabb) -> bool {
            self.test_aabb(aabb) != Intersection::Outside
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct CullParams {
        // The camera in world space (used for the distance limit).
        pub camera: Vec3,
        // True when the matrix is relative to the camera (floating origin), as most renderers do.
        pub camera_relative: bool,
        // Sections further than this (to their nearest point) are skipped. INFINITY disables it.
        pub max_distance: f32,
    }

    impl CullParams {
        pub fn new(camera: Vec3) -> Self {
            Self { camera, camera_relative: false, max_distance: f32::INFINITY }
        }
    }

    #[inline]
    fn section_visible(frustum: &Frustum, pos: [i32; 3], params: &CullParams) -> bool {
        let world = Aabb::from_section(pos);
        let d2 = params.camera.clamp(world.min, world.max).distance_squared(params.camera);
        if d2 > params.max_distance * params.max_distance {
            return false;
        }
        let aabb = if params.camera_relative { world.translated(-params.camera) } else { world };
        frustum.is_visible(&aabb)
    }

    // One flag per section position, in parallel.
    pub fn visible_sections(frustum: &Frustum, positions: &[[i32; 3]], params: &CullParams, parallel: bool) -> Vec<bool> {
        if parallel {
            positions
                .par_iter()
                .with_min_len(256)
                .map(|&pos| section_visible(frustum, pos, params))
                .collect()
        } else {
            positions.iter().map(|&pos| section_visible(frustum, pos, params)).collect()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Options (Options > Mods)
// ---------------------------------------------------------------------------------------------
pub mod config {
    use super::{AtomicU16, AtomicU8, Ordering};

    pub const FACE_CULLING: usize = 0;
    pub const FRUSTUM_CULLING: usize = 1;
    pub const PARALLEL: usize = 2;
    pub const HUD: usize = 3;
    pub const GREEDY_MESHING: usize = 4;
    pub const MESH_CACHING: usize = 5;
    pub const SMOOTH_LIGHTING: usize = 6;
    pub const DISTANCE_LOD: usize = 7;
    pub const DRAW_BATCHING: usize = 8;

    // (key kept in the settings file, label on the button). The index is the option's number.
    pub const TOGGLES: &[(&str, &str)] = &[
        ("face_culling", "Hidden face culling"),
        ("frustum_culling", "Frustum culling"),
        ("parallel", "Parallel processing"),
        ("hud", "Statistics HUD"),
        ("greedy_meshing", "Greedy meshing"),
        ("mesh_caching", "Mesh caching"),
        ("smooth_lighting", "Smooth lighting"),
        ("distance_lod", "Distance LOD"),
        ("draw_batching", "Draw batching"),
    ];

    // The LOD distance is a number, not an ON/OFF option: the button after the toggles cycles through
    // these (in sections / chunks). Sections closer than this are drawn at full detail.
    pub const LOD_KEY: &str = "lod_distance";
    pub const LOD_CHOICES: [(u8, &str); 7] =
        [(4, "4"), (6, "6"), (8, "8"), (12, "12"), (16, "16"), (24, "24"), (32, "32")];
    static LOD_DISTANCE: AtomicU8 = AtomicU8::new(12);
    static LOD_LOADED: AtomicU8 = AtomicU8::new(0);

    pub fn lod_distance() -> u8 {
        LOD_DISTANCE.load(Ordering::Relaxed)
    }

    pub fn set_lod_distance(value: u8) {
        LOD_DISTANCE.store(value.clamp(2, 64), Ordering::Relaxed);
        LOD_LOADED.store(1, Ordering::Relaxed);
    }

    // Next choice above the current one (wraps around); returns the text to keep in the settings file.
    pub fn cycle_lod_distance() -> &'static str {
        let current = lod_distance();
        let (next, text) = LOD_CHOICES.iter().copied().find(|&(v, _)| v > current).unwrap_or(LOD_CHOICES[0]);
        set_lod_distance(next);
        text
    }

    pub fn lod_label() -> String {
        format!("LOD distance: {} chunks", lod_distance())
    }

    const ALL: u16 = (1u16 << TOGGLES.len()) - 1;

    // Everything is ON until the settings files say otherwise.
    static FLAGS: AtomicU16 = AtomicU16::new(ALL);
    static LOADED: AtomicU16 = AtomicU16::new(0);

    #[inline]
    pub fn enabled(option: usize) -> bool {
        FLAGS.load(Ordering::Relaxed) & (1 << option) != 0
    }

    pub fn set(option: usize, on: bool) {
        let bit = 1u16 << option;
        if on {
            FLAGS.fetch_or(bit, Ordering::Relaxed);
        } else {
            FLAGS.fetch_and(!bit, Ordering::Relaxed);
        }
        LOADED.fetch_or(bit, Ordering::Relaxed);
    }

    // Reads every option once from the game's settings (`native_setting`); later calls are free.
    pub fn sync(read: impl Fn(&str) -> Option<String>) {
        if LOD_LOADED.load(Ordering::Relaxed) == 0 {
            if let Some(v) = read(LOD_KEY).and_then(|v| v.trim().parse::<u8>().ok()) {
                set_lod_distance(v);
            }
            LOD_LOADED.store(1, Ordering::Relaxed);
        }
        let loaded = LOADED.load(Ordering::Relaxed);
        if loaded == ALL {
            return;
        }
        for (i, (key, _)) in TOGGLES.iter().enumerate() {
            if loaded & (1 << i) == 0 {
                set(i, read(key).is_none_or(|v| v.trim() != "false"));
            }
        }
    }

    pub fn label(option: usize) -> String {
        format!("{}: {}", TOGGLES[option].1, if enabled(option) { "ON" } else { "OFF" })
    }

    pub fn stored(on: bool) -> &'static str {
        if on { "true" } else { "false" }
    }
}

// ---------------------------------------------------------------------------------------------
// Counters for the HUD
// ---------------------------------------------------------------------------------------------
pub mod stats {
    use super::{AtomicU64, Duration, Ordering};

    // Collected during a frame, moved to LAST_* by `roll` at the frame's end.
    // 0 sections tested, 1 culled, 2 faces possible, 3 hidden, 4 faces before merging, 5 quads after, 6 cache hits, 7 misses,
    // 8 triangles vanilla would draw, 9 triangles drawn, 10 LOD sections, 11 draw calls unbatched, 12 draw calls issued.
    const ZERO: AtomicU64 = AtomicU64::new(0);
    static ACC: [AtomicU64; 13] = [ZERO; 13];
    static LAST: [AtomicU64; 13] = [ZERO; 13];
    static FRAME_EMA_US: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Snapshot {
        pub sections_tested: u64,
        pub sections_culled: u64,
        pub faces_possible: u64,
        pub faces_hidden: u64,
        pub quads_source: u64,
        pub quads_merged: u64,
        pub cache_hits: u64,
        pub cache_misses: u64,
        pub tris_baseline: u64,
        pub tris_drawn: u64,
        pub lod_sections: u64,
        pub draws_unbatched: u64,
        pub draws: u64,
        pub frame_ms: f32,
    }

    pub fn record_sections(tested: u64, culled: u64) {
        ACC[0].fetch_add(tested, Ordering::Relaxed);
        ACC[1].fetch_add(culled, Ordering::Relaxed);
    }

    pub fn record_faces(possible: u64, hidden: u64) {
        ACC[2].fetch_add(possible, Ordering::Relaxed);
        ACC[3].fetch_add(hidden, Ordering::Relaxed);
    }

    pub fn record_quads(source: u64, merged: u64) {
        ACC[4].fetch_add(source, Ordering::Relaxed);
        ACC[5].fetch_add(merged, Ordering::Relaxed);
    }

    pub fn record_cache(hits: u64, misses: u64) {
        ACC[6].fetch_add(hits, Ordering::Relaxed);
        ACC[7].fetch_add(misses, Ordering::Relaxed);
    }

    // Triangles vanilla would draw (every face of every block) vs. what the meshers produced.
    pub fn record_polygons(baseline: u64, drawn: u64) {
        ACC[8].fetch_add(baseline, Ordering::Relaxed);
        ACC[9].fetch_add(drawn, Ordering::Relaxed);
    }

    pub fn record_lod(sections: u64) {
        ACC[10].fetch_add(sections, Ordering::Relaxed);
    }

    pub fn record_draws(unbatched: u64, issued: u64) {
        ACC[11].fetch_add(unbatched, Ordering::Relaxed);
        ACC[12].fetch_add(issued, Ordering::Relaxed);
    }

    // Smoothed frame time (exponential average, 1/16 weight).
    pub fn record_frame(elapsed: Duration) {
        let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        let old = FRAME_EMA_US.load(Ordering::Relaxed);
        let new = if old == 0 { us } else { (old * 15 + us) / 16 };
        FRAME_EMA_US.store(new, Ordering::Relaxed);
    }

    // Ends the frame: what was counted becomes the visible numbers.
    pub fn roll() {
        for (acc, last) in ACC.iter().zip(&LAST) {
            let value = acc.swap(0, Ordering::Relaxed);
            // Frames without any culling work keep the previous numbers on screen.
            if value != 0 {
                last.store(value, Ordering::Relaxed);
            }
        }
    }

    pub fn snapshot() -> Snapshot {
        Snapshot {
            sections_tested: LAST[0].load(Ordering::Relaxed),
            sections_culled: LAST[1].load(Ordering::Relaxed),
            faces_possible: LAST[2].load(Ordering::Relaxed),
            faces_hidden: LAST[3].load(Ordering::Relaxed),
            quads_source: LAST[4].load(Ordering::Relaxed),
            quads_merged: LAST[5].load(Ordering::Relaxed),
            cache_hits: LAST[6].load(Ordering::Relaxed),
            cache_misses: LAST[7].load(Ordering::Relaxed),
            tris_baseline: LAST[8].load(Ordering::Relaxed),
            tris_drawn: LAST[9].load(Ordering::Relaxed),
            lod_sections: LAST[10].load(Ordering::Relaxed),
            draws_unbatched: LAST[11].load(Ordering::Relaxed),
            draws: LAST[12].load(Ordering::Relaxed),
            frame_ms: FRAME_EMA_US.load(Ordering::Relaxed) as f32 / 1000.0,
        }
    }

    pub fn percent(part: u64, whole: u64) -> f32 {
        if whole == 0 { 0.0 } else { part as f32 * 100.0 / whole as f32 }
    }
}

// ---------------------------------------------------------------------------------------------
// Greedy meshing (merges coplanar faces of the same block + light into big quads)
// ---------------------------------------------------------------------------------------------
pub mod greedy_mesh {
    use super::face_cull::{self, Execution, FaceMask};
    use super::section::{index, BlockId, BlockProps, Face, Neighbors, Section, AREA, SIZE, VOLUME};
    use rayon::prelude::*;

    // A merged face. (x, y, z) is the block holding the quad's minimum (u, v) corner; the quad
    // covers `w` blocks along the face's u axis and `h` blocks along its v axis.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Quad {
        pub x: u8,
        pub y: u8,
        pub z: u8,
        pub face: Face,
        pub w: u8,
        pub h: u8,
        pub block: BlockId,
        pub light: u8,
        // v3, per corner in CORNERS order: AO level (0 open .. 3 darkest) and smooth light.
        // Flat meshing: ao = [0; 4], corner_light = [light; 4].
        pub ao: [u8; 4],
        pub corner_light: [u8; 4],
    }

    // (normal axis, u axis, v axis) per face, chosen so that u x v = +normal (axes: 0 = X, 1 = Y, 2 = Z).
    pub const fn axes(face: Face) -> (usize, usize, usize) {
        match face {
            Face::NegX | Face::PosX => (0, 1, 2),
            Face::NegY | Face::PosY => (1, 2, 0),
            Face::NegZ | Face::PosZ => (2, 0, 1),
        }
    }

    pub const fn is_positive(face: Face) -> bool {
        matches!(face, Face::PosX | Face::PosY | Face::PosZ)
    }

    // Corner order (u, v): (0,0) (1,0) (1,1) (0,1).
    const CORNERS: [[u8; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];

    impl Quad {
        // Section-local corner positions, 0..=16 per axis (a face on the +side sits on the next block line).
        pub fn corners(&self) -> [[u8; 3]; 4] {
            let (n, ua, va) = axes(self.face);
            let mut base = [self.x, self.y, self.z];
            if is_positive(self.face) {
                base[n] += 1;
            }
            CORNERS.map(|[cu, cv]| {
                let mut c = base;
                c[ua] += cu * self.w;
                c[va] += cv * self.h;
                c
            })
        }

        // Texture coordinates in block units (0..=16): the texture repeats once per block.
        pub fn uvs(&self) -> [[u8; 2]; 4] {
            CORNERS.map(|[cu, cv]| [cu * self.w, cv * self.h])
        }

        pub fn area(&self) -> u32 {
            self.w as u32 * self.h as u32
        }
    }

    // Triangle indices of the quad whose first vertex is `base` (counter-clockwise seen from outside).
    pub const fn quad_indices(face: Face, base: u32) -> [u32; 6] {
        if is_positive(face) {
            [base, base + 1, base + 2, base, base + 2, base + 3]
        } else {
            [base, base + 2, base + 1, base, base + 3, base + 2]
        }
    }

    // Same, but the diagonal follows the AO (anisotropy fix): split along the darker pair so a shaded
    // corner does not bleed across the quad. Identical to `quad_indices` for flat shading.
    pub const fn quad_indices_ao(face: Face, base: u32, ao: [u8; 4]) -> [u32; 6] {
        if ao[0] + ao[2] > ao[1] + ao[3] {
            if is_positive(face) {
                [base + 1, base + 2, base + 3, base + 1, base + 3, base]
            } else {
                [base + 1, base + 3, base + 2, base + 1, base, base + 3]
            }
        } else {
            quad_indices(face, base)
        }
    }

    #[derive(Clone, Debug, Default)]
    pub struct GreedyMesh {
        pub quads: Vec<Quad>,
        // Visible faces before merging (what plain face culling would have drawn).
        pub source_faces: u32,
    }

    impl GreedyMesh {
        pub fn quad_count(&self) -> u32 {
            self.quads.len() as u32
        }

        pub fn vertex_count(&self) -> u32 {
            self.quad_count() * 4
        }

        pub fn index_count(&self) -> u32 {
            self.quad_count() * 6
        }

        pub fn saved_vertices(&self) -> u32 {
            (self.source_faces * 4).saturating_sub(self.vertex_count())
        }

        // One 1x1 quad per visible face: the result of plain face culling, in the same format.
        pub fn from_faces(mask: &FaceMask, section: &Section, light: Option<&[u8]>) -> Self {
            Self::from_faces_ao(mask, section, light, None)
        }

        // Same, with smooth lighting + vertex AO per corner when `ao` is given.
        pub fn from_faces_ao(
            mask: &FaceMask,
            section: &Section,
            light: Option<&[u8]>,
            ao: Option<AoContext<'_>>,
        ) -> Self {
            let light = valid_light(light);
            let mut quads = Vec::with_capacity(mask.visible_faces as usize);
            for (i, &bits) in mask.bits().iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let (x, z, y) = (i & 15, (i >> 4) & 15, i >> 8);
                for face in Face::ALL {
                    if bits & face.bit() != 0 {
                        let base = face_light(light, face, x, y, z);
                        let shade = shade_of(section, ao.as_ref(), light, face, [x, y, z], base);
                        quads.push(Quad {
                            x: x as u8,
                            y: y as u8,
                            z: z as u8,
                            face,
                            w: 1,
                            h: 1,
                            block: section.blocks()[i],
                            light: shade.light[0],
                            ao: shade.ao,
                            corner_light: shade.light,
                        });
                    }
                }
            }
            Self { quads, source_faces: mask.visible_faces }
        }
    }

    // One section to mesh with everything the mesher needs.
    pub struct MeshJob<'a> {
        pub pos: [i32; 3],
        pub section: &'a Section,
        pub neighbors: Neighbors<'a>,
        // Optional packed light per block (4096 bytes, same indexing as the blocks): sky << 4 | block.
        pub light: Option<&'a [u8]>,
        // The chunk's update counter (bumped on every edit of it and of its neighbours' borders).
        // None: the cache derives a content hash instead (slower, always correct).
        pub version: Option<u64>,
        // v3: level of detail chosen by the caller (`engine::lod_level`); 0 = full detail.
        pub lod: u8,
    }

    pub(super) fn valid_light(light: Option<&[u8]>) -> Option<&[u8]> {
        light.filter(|l| l.len() == VOLUME)
    }

    // The light a face receives: the block in front of it (own block at a section border).
    #[inline(always)]
    pub(super) fn face_light(light: Option<&[u8]>, face: Face, x: usize, y: usize, z: usize) -> u8 {
        let Some(l) = light else {
            return 0;
        };
        let [dx, dy, dz] = face.offset();
        let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
        let size = SIZE as i32;
        if (0..size).contains(&nx) && (0..size).contains(&ny) && (0..size).contains(&nz) {
            l[index(nx as usize, ny as usize, nz as usize)]
        } else {
            l[index(x, y, z)]
        }
    }

    #[inline(always)]
    fn cell(n: usize, ua: usize, va: usize, d: usize, u: usize, v: usize) -> [usize; 3] {
        let mut p = [0usize; 3];
        p[n] = d;
        p[ua] = u;
        p[va] = v;
        p
    }

    // Smooth lighting inputs: the neighbouring sections and the opacity table (to know what occludes).
    #[derive(Clone, Copy)]
    pub struct AoContext<'a> {
        pub nb: Neighbors<'a>,
        pub props: &'a BlockProps,
    }

    // Per-corner shading of one face (CORNERS order): AO level 0 = open .. 3 = darkest, and light (sky << 4 | block).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Shade {
        pub ao: [u8; 4],
        pub light: [u8; 4],
    }

    impl Shade {
        pub const fn flat(light: u8) -> Self {
            Self { ao: [0; 4], light: [light; 4] }
        }

        // Same AO and light on all four corners: such faces can still be merged into big quads.
        pub fn is_flat(&self) -> bool {
            self.ao.iter().all(|&a| a == self.ao[0]) && self.light.iter().all(|&l| l == self.light[0])
        }
    }

    // Does the block at section-local `p` (may lie one block outside) occlude? Positions outside on
    // two or more axes (diagonal sections) are not available: they count as open.
    fn solid_at(section: &Section, ctx: &AoContext<'_>, p: [i32; 3]) -> bool {
        let size = SIZE as i32;
        let outside = p.iter().filter(|&&v| !(0..size).contains(&v)).count();
        match outside {
            0 => ctx.props.is_opaque(section.get(p[0] as usize, p[1] as usize, p[2] as usize)),
            1 => {
                let face = if p[0] < 0 {
                    Face::NegX
                } else if p[0] >= size {
                    Face::PosX
                } else if p[1] < 0 {
                    Face::NegY
                } else if p[1] >= size {
                    Face::PosY
                } else if p[2] < 0 {
                    Face::NegZ
                } else {
                    Face::PosZ
                };
                match ctx.nb.get(face) {
                    Some(other) => {
                        let q = p.map(|v| v.rem_euclid(size) as usize);
                        ctx.props.is_opaque(other.get(q[0], q[1], q[2]))
                    }
                    None => false,
                }
            }
            _ => false,
        }
    }

    fn light_at(light: &[u8], p: [i32; 3]) -> Option<u8> {
        let size = SIZE as i32;
        if p.iter().all(|&v| (0..size).contains(&v)) {
            Some(light[index(p[0] as usize, p[1] as usize, p[2] as usize)])
        } else {
            None
        }
    }

    // Classic vertex AO: two solid sides make the corner fully dark, otherwise count the solid ones.
    const fn ao_level(side1: bool, side2: bool, corner: bool) -> u8 {
        if side1 && side2 { 3 } else { side1 as u8 + side2 as u8 + corner as u8 }
    }

    // Smooth lighting + AO of the face of block (x, y, z): every corner looks at the 3 blocks around it
    // (two sides and the diagonal) next to the cell in front of the face. Light is the average of the
    // non-occluding ones (the corner is skipped when both sides are solid). `base_light` stands in for
    // samples that lie outside the section.
    pub fn face_shade(
        section: &Section,
        ctx: &AoContext<'_>,
        light: Option<&[u8]>,
        face: Face,
        [x, y, z]: [usize; 3],
        base_light: u8,
    ) -> Shade {
        let (n, ua, va) = axes(face);
        let mut front = [x as i32, y as i32, z as i32];
        front[n] += if is_positive(face) { 1 } else { -1 };
        let mut shade = Shade::flat(base_light);
        for (i, [cu, cv]) in CORNERS.iter().copied().enumerate() {
            let du = if cu == 0 { -1 } else { 1 };
            let dv = if cv == 0 { -1 } else { 1 };
            let mut p1 = front;
            p1[ua] += du;
            let mut p2 = front;
            p2[va] += dv;
            let mut pc = p1;
            pc[va] += dv;
            let (s1, s2, c) = (solid_at(section, ctx, p1), solid_at(section, ctx, p2), solid_at(section, ctx, pc));
            shade.ao[i] = ao_level(s1, s2, c);
            if let Some(l) = light {
                let samples = [(front, false), (p1, s1), (p2, s2), (pc, c || (s1 && s2))];
                let (mut sky, mut blk, mut cnt) = (0u32, 0u32, 0u32);
                for (p, solid) in samples {
                    if solid {
                        continue;
                    }
                    let v = light_at(l, p).unwrap_or(base_light);
                    sky += (v >> 4) as u32;
                    blk += (v & 15) as u32;
                    cnt += 1;
                }
                if cnt > 0 {
                    shade.light[i] = ((((sky + cnt / 2) / cnt) as u8) << 4) | (((blk + cnt / 2) / cnt) as u8);
                }
            }
        }
        shade
    }

    fn shade_of(
        section: &Section,
        ctx: Option<&AoContext<'_>>,
        light: Option<&[u8]>,
        face: Face,
        pos: [usize; 3],
        base: u8,
    ) -> Shade {
        match ctx {
            Some(ctx) => face_shade(section, ctx, light, face, pos, base),
            None => Shade::flat(base),
        }
    }

    // Cell key: valid | solo | AO (4 x 2 bits) << 24 | light << 16 | block id. 0 = no face here (or already merged).
    // `solo` cells (corners shaded differently) never merge: a merged quad would interpolate wrongly.
    const KEY_VALID: u64 = 1 << 40;
    const KEY_SOLO: u64 = 1 << 41;

    fn pack_ao(ao: [u8; 4]) -> u64 {
        (ao[0] | (ao[1] << 2) | (ao[2] << 4) | (ao[3] << 6)) as u64
    }

    // Merges one 16x16 slice of one face direction.
    fn mesh_slice(
        section: &Section,
        mask: &FaceMask,
        light: Option<&[u8]>,
        ao: Option<&AoContext<'_>>,
        face: Face,
        d: usize,
        out: &mut Vec<Quad>,
    ) {
        let (n, ua, va) = axes(face);
        let mut cells = [0u64; AREA];
        let mut shades = [Shade::flat(0); AREA];
        let mut any = false;
        for v in 0..SIZE {
            for u in 0..SIZE {
                let [x, y, z] = cell(n, ua, va, d, u, v);
                if mask.faces_at(x, y, z) & face.bit() != 0 {
                    let id = section.get(x, y, z) as u64;
                    let base = face_light(light, face, x, y, z);
                    let shade = shade_of(section, ao, light, face, [x, y, z], base);
                    let flag = if shade.is_flat() { KEY_VALID } else { KEY_VALID | KEY_SOLO };
                    cells[v * SIZE + u] = flag | (pack_ao(shade.ao) << 24) | ((shade.light[0] as u64) << 16) | id;
                    shades[v * SIZE + u] = shade;
                    any = true;
                }
            }
        }
        if !any {
            return;
        }
        for v in 0..SIZE {
            let mut u = 0;
            while u < SIZE {
                let key = cells[v * SIZE + u];
                if key == 0 {
                    u += 1;
                    continue;
                }
                let (mut w, mut h) = (1usize, 1usize);
                if key & KEY_SOLO == 0 {
                    while u + w < SIZE && cells[v * SIZE + u + w] == key {
                        w += 1;
                    }
                    'grow: while v + h < SIZE {
                        for k in 0..w {
                            if cells[(v + h) * SIZE + u + k] != key {
                                break 'grow;
                            }
                        }
                        h += 1;
                    }
                }
                let shade = shades[v * SIZE + u];
                for dv in 0..h {
                    for du in 0..w {
                        cells[(v + dv) * SIZE + u + du] = 0;
                    }
                }
                let [x, y, z] = cell(n, ua, va, d, u, v);
                out.push(Quad {
                    x: x as u8,
                    y: y as u8,
                    z: z as u8,
                    face,
                    w: w as u8,
                    h: h as u8,
                    block: (key & 0xFFFF) as BlockId,
                    light: shade.light[0],
                    ao: shade.ao,
                    corner_light: shade.light,
                });
                u += w;
            }
        }
    }

    // Greedy meshing from an already computed face mask: 6 faces x 16 slices = 96 independent tasks.
    pub fn mesh_from_mask(section: &Section, mask: &FaceMask, light: Option<&[u8]>, execution: Execution) -> GreedyMesh {
        mesh_from_mask_ao(section, mask, light, execution, None)
    }

    // v3: with `ao` the quads carry per-corner smooth light + AO (only equally shaded faces merge).
    pub fn mesh_from_mask_ao(
        section: &Section,
        mask: &FaceMask,
        light: Option<&[u8]>,
        execution: Execution,
        ao: Option<AoContext<'_>>,
    ) -> GreedyMesh {
        if mask.is_empty() {
            return GreedyMesh::default();
        }
        let light = valid_light(light);
        let task = |t: usize| {
            let mut quads = Vec::new();
            mesh_slice(section, mask, light, ao.as_ref(), Face::ALL[t / SIZE], t % SIZE, &mut quads);
            quads
        };
        let tasks = Face::ALL.len() * SIZE;
        let quads: Vec<Quad> = match execution {
            Execution::Sequential => (0..tasks).flat_map(&task).collect(),
            Execution::Parallel => {
                let parts: Vec<Vec<Quad>> = (0..tasks).into_par_iter().map(&task).collect();
                parts.into_iter().flatten().collect()
            }
        };
        GreedyMesh { quads, source_faces: mask.visible_faces }
    }

    // Culls hidden faces (when `cull`) and merges what is left.
    pub fn mesh_section(
        section: &Section,
        nb: &Neighbors<'_>,
        props: &BlockProps,
        light: Option<&[u8]>,
        cull: bool,
        execution: Execution,
    ) -> GreedyMesh {
        let mask = if cull {
            face_cull::compute_mask(section, nb, props, execution)
        } else {
            FaceMask::all_visible(section)
        };
        mesh_from_mask(section, &mask, light, execution)
    }

    // Many sections at once: one rayon task per section.
    pub fn mesh_sections(jobs: &[MeshJob<'_>], props: &BlockProps, cull: bool) -> Vec<GreedyMesh> {
        jobs.par_iter()
            .map(|job| mesh_section(job.section, &job.neighbors, props, job.light, cull, Execution::Sequential))
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Compact vertex packing (one u64 per vertex instead of ~40 bytes of f32)
// ---------------------------------------------------------------------------------------------
pub mod vertex_pack {
    use super::greedy_mesh::{quad_indices_ao, GreedyMesh, Quad};

    // u64 layout (little endian; in the shader lo = bits 0..32, hi = bits 32..64):
    //   0..5 x   5..10 y   10..15 z      section-local position, 0..=16
    //   15..18 face   18..20 corner      Face as u8, quad corner 0..3
    //   20..25 u   25..30 v              texture repeat in blocks, 0..=16
    //   30..38 light                     sky << 4 | block
    //   38..54 block id                  54..56 ambient occlusion (0 open .. 3 darkest)
    //   56..64 reserved (0)
    pub const STRIDE_BYTES: usize = 8;
    // What an unpacked vertex costs (pos 3 x f32, uv 2 x f32, normal 3 x f32, light f32, id u32 ...).
    pub const LEGACY_STRIDE_BYTES: usize = 40;
    // wgpu: VertexFormat::Uint32x2 at shader location 0.
    pub const WGSL_UNPACK: &str = "struct PackedVertex { pos: vec3<f32>, face: u32, corner: u32, uv: vec2<f32>, light: u32, block: u32, ao: u32 };\n\
fn unpack_vertex(lo: u32, hi: u32) -> PackedVertex {\n\
    var v: PackedVertex;\n\
    v.pos = vec3<f32>(f32(lo & 31u), f32((lo >> 5u) & 31u), f32((lo >> 10u) & 31u));\n\
    v.face = (lo >> 15u) & 7u;\n\
    v.corner = (lo >> 18u) & 3u;\n\
    v.uv = vec2<f32>(f32((lo >> 20u) & 31u), f32((lo >> 25u) & 31u));\n\
    v.light = ((lo >> 30u) & 3u) | ((hi & 63u) << 2u);\n\
    v.block = (hi >> 6u) & 65535u;\n\
    v.ao = (hi >> 22u) & 3u;\n\
    return v;\n\
}\n\
fn ao_factor(ao: u32) -> f32 {\n\
    return 1.0 - 0.18 * f32(ao);\n\
}\n";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Vertex {
        pub pos: [u8; 3],
        pub face: u8,
        pub corner: u8,
        pub uv: [u8; 2],
        pub light: u8,
        pub block: u16,
        pub ao: u8,
    }

    const fn field(value: u64, bits: u32, shift: u32) -> u64 {
        (value & ((1u64 << bits) - 1)) << shift
    }

    const fn take(packed: u64, bits: u32, shift: u32) -> u64 {
        (packed >> shift) & ((1u64 << bits) - 1)
    }

    pub const fn pack(v: Vertex) -> u64 {
        field(v.pos[0] as u64, 5, 0)
            | field(v.pos[1] as u64, 5, 5)
            | field(v.pos[2] as u64, 5, 10)
            | field(v.face as u64, 3, 15)
            | field(v.corner as u64, 2, 18)
            | field(v.uv[0] as u64, 5, 20)
            | field(v.uv[1] as u64, 5, 25)
            | field(v.light as u64, 8, 30)
            | field(v.block as u64, 16, 38)
            | field(v.ao as u64, 2, 54)
    }

    pub const fn unpack(bits: u64) -> Vertex {
        Vertex {
            pos: [take(bits, 5, 0) as u8, take(bits, 5, 5) as u8, take(bits, 5, 10) as u8],
            face: take(bits, 3, 15) as u8,
            corner: take(bits, 2, 18) as u8,
            uv: [take(bits, 5, 20) as u8, take(bits, 5, 25) as u8],
            light: take(bits, 8, 30) as u8,
            block: take(bits, 16, 38) as u16,
            ao: take(bits, 2, 54) as u8,
        }
    }

    pub fn pack_quad(q: &Quad) -> [u64; 4] {
        let (corners, uvs) = (q.corners(), q.uvs());
        let mut out = [0u64; 4];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = pack(Vertex {
                pos: corners[i],
                face: q.face as u8,
                corner: i as u8,
                uv: uvs[i],
                light: q.corner_light[i],
                block: q.block,
                ao: q.ao[i],
            });
        }
        out
    }

    // 32-bit variant for terrain whose block id / uv come from per-quad data:
    //   0..5 x  5..10 y  10..15 z  15..18 face  18..20 corner  20..28 light
    pub const fn pack_compact(pos: [u8; 3], face: u8, corner: u8, light: u8) -> u32 {
        (field(pos[0] as u64, 5, 0)
            | field(pos[1] as u64, 5, 5)
            | field(pos[2] as u64, 5, 10)
            | field(face as u64, 3, 15)
            | field(corner as u64, 2, 18)
            | field(light as u64, 8, 20)) as u32
    }

    pub const fn unpack_compact(bits: u32) -> ([u8; 3], u8, u8, u8) {
        let b = bits as u64;
        (
            [take(b, 5, 0) as u8, take(b, 5, 5) as u8, take(b, 5, 10) as u8],
            take(b, 3, 15) as u8,
            take(b, 2, 18) as u8,
            take(b, 8, 20) as u8,
        )
    }

    // Camera-relative origin of a section: (section * 16 - camera) computed in f64, then narrowed,
    // so far-away worlds keep full precision. Add it to the unpacked position in the vertex shader;
    // depth is untouched, so Reversed-Z projections keep working.
    pub fn section_offset(section_pos: [i32; 3], camera: [f64; 3]) -> [f32; 3] {
        [
            (section_pos[0] as f64 * 16.0 - camera[0]) as f32,
            (section_pos[1] as f64 * 16.0 - camera[1]) as f32,
            (section_pos[2] as f64 * 16.0 - camera[2]) as f32,
        ]
    }

    // 16-bit indices when the section has at most 65536 vertices (almost always), else 32-bit.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Indices {
        U16(Vec<u16>),
        U32(Vec<u32>),
    }

    impl Default for Indices {
        fn default() -> Self {
            Indices::U16(Vec::new())
        }
    }

    impl Indices {
        pub fn len(&self) -> usize {
            match self {
                Indices::U16(v) => v.len(),
                Indices::U32(v) => v.len(),
            }
        }

        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        pub fn is_u16(&self) -> bool {
            matches!(self, Indices::U16(_))
        }

        pub fn stride(&self) -> usize {
            if self.is_u16() { 2 } else { 4 }
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct PackedMesh {
        pub vertices: Vec<u64>,
        pub indices: Indices,
    }

    impl PackedMesh {
        pub fn is_empty(&self) -> bool {
            self.vertices.is_empty()
        }

        pub fn vertex_count(&self) -> u32 {
            self.vertices.len() as u32
        }

        pub fn index_count(&self) -> u32 {
            self.indices.len() as u32
        }

        // Bytes this mesh occupies in VRAM.
        pub fn vram_bytes(&self) -> usize {
            self.vertices.len() * STRIDE_BYTES + self.indices.len() * self.indices.stride()
        }

        // Bytes the same geometry costs in the unpacked vertex format with 32-bit indices.
        pub fn legacy_bytes(&self) -> usize {
            self.vertices.len() * LEGACY_STRIDE_BYTES + self.indices.len() * 4
        }

        // Little-endian bytes for `queue.write_buffer` (vertex buffer: Uint32x2).
        pub fn vertex_bytes(&self) -> Vec<u8> {
            self.vertices.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        // Little-endian bytes of the index buffer (wgpu::IndexFormat::Uint16 when `is_u16`).
        pub fn index_bytes(&self) -> Vec<u8> {
            match &self.indices {
                Indices::U16(v) => v.iter().flat_map(|i| i.to_le_bytes()).collect(),
                Indices::U32(v) => v.iter().flat_map(|i| i.to_le_bytes()).collect(),
            }
        }
    }

    pub fn pack_mesh(mesh: &GreedyMesh) -> PackedMesh {
        let mut vertices: Vec<u64> = Vec::with_capacity(mesh.quads.len() * 4);
        let mut indices: Vec<u32> = Vec::with_capacity(mesh.quads.len() * 6);
        for q in &mesh.quads {
            let base = vertices.len() as u32;
            vertices.extend_from_slice(&pack_quad(q));
            indices.extend_from_slice(&quad_indices_ao(q.face, base, q.ao));
        }
        let indices = if vertices.len() <= 65536 {
            Indices::U16(indices.iter().map(|&i| i as u16).collect())
        } else {
            Indices::U32(indices)
        };
        PackedMesh { vertices, indices }
    }
}

// ---------------------------------------------------------------------------------------------
// Chunk mesh cache
// ---------------------------------------------------------------------------------------------
pub mod mesh_cache {
    use super::greedy_mesh::MeshJob;
    use super::section::{Face, Section};
    use super::vertex_pack::PackedMesh;
    use std::collections::HashMap;
    use std::sync::Arc;

    pub type ChunkPos = [i32; 3];

    const PRIME: u64 = 0x0000_0100_0000_01b3;
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

    struct Entry {
        version: u64,
        mode: u8,
        mesh: Arc<PackedMesh>,
        used: u64,
    }

    // Section position + version + meshing mode -> finished mesh. A static chunk is meshed once;
    // an edit changes its version (or is reported with `invalidate_block`) and only then it is rebuilt.
    pub struct MeshCache {
        map: HashMap<ChunkPos, Entry>,
        capacity: usize,
        tick: u64,
        pub hits: u64,
        pub misses: u64,
    }

    impl MeshCache {
        pub fn new(capacity: usize) -> Self {
            Self { map: HashMap::new(), capacity: capacity.max(1), tick: 0, hits: 0, misses: 0 }
        }

        pub fn len(&self) -> usize {
            self.map.len()
        }

        pub fn is_empty(&self) -> bool {
            self.map.is_empty()
        }

        pub fn clear(&mut self) {
            self.map.clear();
        }

        // The cached mesh when position, version and mode all match; a stale entry is dropped.
        pub fn get(&mut self, pos: ChunkPos, version: u64, mode: u8) -> Option<Arc<PackedMesh>> {
            self.tick += 1;
            let tick = self.tick;
            let found = self.map.get_mut(&pos).map(|e| {
                if e.version == version && e.mode == mode {
                    e.used = tick;
                    Some(Arc::clone(&e.mesh))
                } else {
                    None
                }
            });
            match found {
                Some(Some(mesh)) => {
                    self.hits += 1;
                    Some(mesh)
                }
                Some(None) => {
                    self.map.remove(&pos);
                    self.misses += 1;
                    None
                }
                None => {
                    self.misses += 1;
                    None
                }
            }
        }

        pub fn insert(&mut self, pos: ChunkPos, version: u64, mode: u8, mesh: Arc<PackedMesh>) {
            self.tick += 1;
            self.map.insert(pos, Entry { version, mode, mesh, used: self.tick });
            if self.map.len() > self.capacity {
                self.evict();
            }
        }

        // Drops the least recently used eighth of the cache.
        fn evict(&mut self) {
            let keep = self.capacity - self.capacity / 8;
            let excess = self.map.len().saturating_sub(keep);
            let mut order: Vec<(u64, ChunkPos)> = self.map.iter().map(|(k, e)| (e.used, *k)).collect();
            order.sort_unstable();
            for (_, key) in order.into_iter().take(excess) {
                self.map.remove(&key);
            }
        }

        pub fn invalidate(&mut self, pos: ChunkPos) -> bool {
            self.map.remove(&pos).is_some()
        }

        // The section and its six neighbours (their border faces depend on it).
        pub fn invalidate_around(&mut self, pos: ChunkPos) -> usize {
            let mut removed = self.invalidate(pos) as usize;
            for face in Face::ALL {
                let [dx, dy, dz] = face.offset();
                removed += self.invalidate([pos[0] + dx, pos[1] + dy, pos[2] + dz]) as usize;
            }
            removed
        }

        // A block was broken or placed at world coordinates `block`: its section is rebuilt, and so
        // are the neighbouring sections when the block sits on a border.
        pub fn invalidate_block(&mut self, block: [i32; 3]) -> usize {
            let pos = block.map(|v| v.div_euclid(16));
            let local = block.map(|v| v.rem_euclid(16));
            let mut removed = self.invalidate(pos) as usize;
            for axis in 0..3 {
                for (edge, step) in [(0, -1), (15, 1)] {
                    if local[axis] == edge {
                        let mut other = pos;
                        other[axis] += step;
                        removed += self.invalidate(other) as usize;
                    }
                }
            }
            removed
        }
    }

    pub fn hash_bytes(bytes: &[u8]) -> u64 {
        bytes.iter().fold(OFFSET, |h, &b| (h ^ b as u64).wrapping_mul(PRIME))
    }

    // Hash of a section's blocks.
    pub fn content_hash(section: &Section) -> u64 {
        section.blocks().iter().fold(OFFSET, |h, &b| (h ^ b as u64).wrapping_mul(PRIME))
    }

    pub fn combine(own: u64, others: &[u64]) -> u64 {
        others.iter().fold(own ^ OFFSET, |h, &o| (h ^ o).wrapping_mul(PRIME).rotate_left(27) ^ (h >> 31))
    }

    // Version derived from the data itself: blocks, light and the six neighbours' blocks.
    pub fn auto_version(job: &MeshJob<'_>) -> u64 {
        let mut parts = [0u64; 7];
        parts[0] = job.light.map_or(0, hash_bytes);
        for face in Face::ALL {
            parts[1 + face as usize] = job.neighbors.get(face).map_or(0, content_hash);
        }
        combine(content_hash(job.section), &parts)
    }
}

// ---------------------------------------------------------------------------------------------
// v3: distance LOD (far sections are meshed on a coarser grid)
// ---------------------------------------------------------------------------------------------
pub mod lod_mesher {
    use super::greedy_mesh::{axes, face_light, is_positive, GreedyMesh, Quad};
    use super::section::{BlockId, BlockProps, Face, Neighbors, Section, AIR, SIZE, VOLUME};

    // Level 1 = 2x2x2 blocks per cell, 2 = 4x4x4, 3 = 8x8x8. Level 0 is the normal mesher.
    pub const MAX_LEVEL: u8 = 3;

    // Section distance -> level. `lod_distance` (in sections) is the player's option: inside it the
    // section is full detail, every further `lod_distance` sections the grid gets one level coarser.
    pub fn level_for(distance: f32, lod_distance: u32) -> u8 {
        let step = lod_distance.max(1) as f32;
        if distance < step { 0 } else { ((distance / step) as u8).min(MAX_LEVEL) }
    }

    const FILLED: u32 = 1 << 17;
    const OPAQUE: u32 = 1 << 16;

    // The block standing for the f*f*f blocks of one coarse cell: the most common non-air block, and the
    // cell counts as filled when at least half of its blocks are not air. 0 = empty.
    fn coarse_cell(section: &Section, props: &BlockProps, f: usize, c: [usize; 3]) -> u32 {
        let mut tally: Vec<(BlockId, u16)> = Vec::with_capacity(4);
        let mut filled = 0usize;
        for y in 0..f {
            for z in 0..f {
                for x in 0..f {
                    let id = section.get(c[0] * f + x, c[1] * f + y, c[2] * f + z);
                    if id == AIR {
                        continue;
                    }
                    filled += 1;
                    match tally.iter_mut().find(|e| e.0 == id) {
                        Some(e) => e.1 += 1,
                        None => tally.push((id, 1)),
                    }
                }
            }
        }
        if filled * 2 < f * f * f {
            return 0;
        }
        let Some((id, _)) = tally.iter().copied().max_by_key(|&(id, n)| (n, id)) else {
            return 0;
        };
        let opaque = if props.is_opaque(id) { OPAQUE } else { 0 };
        FILLED | opaque | id as u32
    }

    // Does `other` (the cell in front of `cell`'s face) hide that face?
    fn hides(other: u32, cell: u32, props: &BlockProps) -> bool {
        if other & FILLED == 0 {
            return false;
        }
        let id = (other & 0xFFFF) as BlockId;
        other & OPAQUE != 0 || (id == (cell & 0xFFFF) as BlockId && props.hides_same(id))
    }

    // Greedy-meshes the coarse grid of `section`. Quads are expressed in block units, so the vertex
    // packing, the shader and the batcher need no changes. No AO here (it is invisible at distance).
    // `source_faces` is left 0: the caller knows the full-detail face count.
    pub fn mesh_section(
        section: &Section,
        nb: &Neighbors<'_>,
        props: &BlockProps,
        light: Option<&[u8]>,
        level: u8,
    ) -> GreedyMesh {
        let level = level.clamp(1, MAX_LEVEL);
        let f = 1usize << level;
        let n = SIZE / f;
        let at = |x: usize, y: usize, z: usize| (y * n + z) * n + x;
        let light = light.filter(|l| l.len() == VOLUME);

        let mut grid = vec![0u32; n * n * n];
        for y in 0..n {
            for z in 0..n {
                for x in 0..n {
                    grid[at(x, y, z)] = coarse_cell(section, props, f, [x, y, z]);
                }
            }
        }

        // The cell just outside the face: inside the grid, or in the neighbouring section (None = unknown).
        let beyond = |face: Face, p: [i32; 3]| -> Option<u32> {
            let ni = n as i32;
            if p.iter().all(|&v| (0..ni).contains(&v)) {
                return Some(grid[at(p[0] as usize, p[1] as usize, p[2] as usize)]);
            }
            let other = nb.get(face)?;
            let q = p.map(|v| v.rem_euclid(ni) as usize);
            Some(coarse_cell(other, props, f, q))
        };

        let mut quads: Vec<Quad> = Vec::new();
        for face in Face::ALL {
            let (ax, ua, va) = axes(face);
            let step: i32 = if is_positive(face) { 1 } else { -1 };
            for d in 0..n {
                let mut cells = vec![0u32; n * n];
                let mut any = false;
                for v in 0..n {
                    for u in 0..n {
                        let mut c = [0usize; 3];
                        c[ax] = d;
                        c[ua] = u;
                        c[va] = v;
                        let cell = grid[at(c[0], c[1], c[2])];
                        if cell & FILLED == 0 {
                            continue;
                        }
                        let mut p = [c[0] as i32, c[1] as i32, c[2] as i32];
                        p[ax] += step;
                        if beyond(face, p).is_some_and(|other| hides(other, cell, props)) {
                            continue;
                        }
                        // Light of the block in front of the cell's face.
                        let mut o = [c[0] * f, c[1] * f, c[2] * f];
                        if is_positive(face) {
                            o[ax] += f - 1;
                        }
                        let l = light.map_or(0, |l| face_light(Some(l), face, o[0], o[1], o[2]));
                        cells[v * n + u] = cell | ((l as u32) << 18);
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                for v in 0..n {
                    let mut u = 0;
                    while u < n {
                        let key = cells[v * n + u];
                        if key == 0 {
                            u += 1;
                            continue;
                        }
                        let mut w = 1;
                        while u + w < n && cells[v * n + u + w] == key {
                            w += 1;
                        }
                        let mut h = 1;
                        'grow: while v + h < n {
                            for k in 0..w {
                                if cells[(v + h) * n + u + k] != key {
                                    break 'grow;
                                }
                            }
                            h += 1;
                        }
                        for dv in 0..h {
                            for du in 0..w {
                                cells[(v + dv) * n + u + du] = 0;
                            }
                        }
                        // The quad's anchor block: for a +side face the block row touching the plane.
                        let mut o = [0usize; 3];
                        o[ax] = d * f;
                        o[ua] = u * f;
                        o[va] = v * f;
                        if is_positive(face) {
                            o[ax] += f - 1;
                        }
                        let light = ((key >> 18) & 0xFF) as u8;
                        quads.push(Quad {
                            x: o[0] as u8,
                            y: o[1] as u8,
                            z: o[2] as u8,
                            face,
                            w: (w * f) as u8,
                            h: (h * f) as u8,
                            block: (key & 0xFFFF) as BlockId,
                            light,
                            ao: [0; 4],
                            corner_light: [light; 4],
                        });
                        u += w;
                    }
                }
            }
        }
        GreedyMesh { quads, source_faces: 0 }
    }
}

// ---------------------------------------------------------------------------------------------
// v3: draw batching (Opaque / Translucent split + indirect draw commands)
// ---------------------------------------------------------------------------------------------
pub mod draw_batcher {
    use super::section::BlockProps;
    use super::vertex_pack::{self, Indices, PackedMesh};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Material {
        Opaque,
        Translucent,
    }

    // Same layout as wgpu's `DrawIndexedIndirectArgs` (5 x 4 bytes, little endian).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(C)]
    pub struct DrawIndexedIndirect {
        pub index_count: u32,
        pub instance_count: u32,
        pub first_index: u32,
        pub base_vertex: i32,
        // Used as the draw's id: index into `MaterialBatch::origins` (`@builtin(instance_index)`).
        pub first_instance: u32,
    }

    pub const COMMAND_STRIDE: usize = 20;

    impl DrawIndexedIndirect {
        pub fn to_bytes(&self) -> [u8; COMMAND_STRIDE] {
            let mut out = [0u8; COMMAND_STRIDE];
            out[0..4].copy_from_slice(&self.index_count.to_le_bytes());
            out[4..8].copy_from_slice(&self.instance_count.to_le_bytes());
            out[8..12].copy_from_slice(&self.first_index.to_le_bytes());
            out[12..16].copy_from_slice(&self.base_vertex.to_le_bytes());
            out[16..20].copy_from_slice(&self.first_instance.to_le_bytes());
            out
        }
    }

    pub fn material_of(props: &BlockProps, block: u16) -> Material {
        if props.is_opaque(block) { Material::Opaque } else { Material::Translucent }
    }

    // One section's mesh split by material (blocks keep their quads; 4 vertices + 6 indices per quad).
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct MaterialMesh {
        pub opaque: PackedMesh,
        pub translucent: PackedMesh,
    }

    impl MaterialMesh {
        pub fn get(&self, material: Material) -> &PackedMesh {
            match material {
                Material::Opaque => &self.opaque,
                Material::Translucent => &self.translucent,
            }
        }
    }

    fn finish(vertices: Vec<u64>, indices: Vec<u32>) -> PackedMesh {
        let indices = if vertices.len() <= 65536 {
            Indices::U16(indices.iter().map(|&i| i as u16).collect())
        } else {
            Indices::U32(indices)
        };
        PackedMesh { vertices, indices }
    }

    // Splits a packed mesh (as `pack_mesh` makes it) into its opaque and translucent quads.
    // Do it once when the mesh is uploaded, not every frame.
    pub fn split_material(mesh: &PackedMesh, props: &BlockProps) -> MaterialMesh {
        let src: Vec<u32> = match &mesh.indices {
            Indices::U16(v) => v.iter().map(|&i| i as u32).collect(),
            Indices::U32(v) => v.clone(),
        };
        let mut parts: [(Vec<u64>, Vec<u32>); 2] = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        for (q, quad) in mesh.vertices.chunks_exact(4).enumerate() {
            let Some(idx) = src.get(q * 6..q * 6 + 6) else {
                break;
            };
            let block = vertex_pack::unpack(quad[0]).block;
            let target = match material_of(props, block) {
                Material::Opaque => 0,
                Material::Translucent => 1,
            };
            let (vertices, indices) = &mut parts[target];
            let base = vertices.len() as u32;
            vertices.extend_from_slice(quad);
            indices.extend(idx.iter().map(|&i| i.saturating_sub(q as u32 * 4) + base));
        }
        let [(ov, oi), (tv, ti)] = parts;
        MaterialMesh { opaque: finish(ov, oi), translucent: finish(tv, ti) }
    }

    // Everything of one material in ONE vertex buffer, ONE index buffer and ONE command buffer:
    //   pass.set_vertex_buffer(0, vertices); pass.set_index_buffer(indices, format);
    //   pass.multi_draw_indexed_indirect(&commands, 0, commands.len())   // Features::MULTI_DRAW_INDIRECT
    // (first_instance != 0 needs Features::INDIRECT_FIRST_INSTANCE; without these features loop over
    // `commands` with draw_indexed_indirect: the data is identical, only the call count differs.)
    // The shader adds `origins[instance_index].xyz` (camera-relative section origin) to the unpacked position.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct MaterialBatch {
        pub vertices: Vec<u64>,
        pub indices: Indices,
        pub commands: Vec<DrawIndexedIndirect>,
        // vec4 per draw (w = 0) so it can sit in a storage buffer as array<vec4<f32>>.
        pub origins: Vec<[f32; 4]>,
    }

    impl MaterialBatch {
        pub fn is_empty(&self) -> bool {
            self.commands.is_empty()
        }

        pub fn triangle_count(&self) -> u64 {
            self.commands.iter().map(|c| c.index_count as u64 / 3).sum()
        }

        pub fn vertex_bytes(&self) -> Vec<u8> {
            self.vertices.iter().flat_map(|v| v.to_le_bytes()).collect()
        }

        pub fn index_bytes(&self) -> Vec<u8> {
            match &self.indices {
                Indices::U16(v) => v.iter().flat_map(|i| i.to_le_bytes()).collect(),
                Indices::U32(v) => v.iter().flat_map(|i| i.to_le_bytes()).collect(),
            }
        }

        // Bytes of the indirect buffer (wgpu::BufferUsages::INDIRECT).
        pub fn command_bytes(&self) -> Vec<u8> {
            self.commands.iter().flat_map(|c| c.to_bytes()).collect()
        }

        pub fn origin_bytes(&self) -> Vec<u8> {
            self.origins.iter().flatten().flat_map(|f| f.to_le_bytes()).collect()
        }
    }

    struct Item<'a> {
        pos: [i32; 3],
        dist2: f64,
        mesh: &'a PackedMesh,
    }

    fn assemble(camera: [f64; 3], items: &[Item<'_>]) -> MaterialBatch {
        // base_vertex makes 16-bit indices work for the merged buffer; one 32-bit mesh forces 32-bit for all.
        let all_u16 = items.iter().all(|i| i.mesh.indices.is_u16());
        let mut batch = MaterialBatch::default();
        let mut idx16: Vec<u16> = Vec::new();
        let mut idx32: Vec<u32> = Vec::new();
        for item in items {
            let mesh = item.mesh;
            if mesh.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let first_index = (if all_u16 { idx16.len() } else { idx32.len() }) as u32;
            match &mesh.indices {
                Indices::U16(v) if all_u16 => idx16.extend_from_slice(v),
                Indices::U16(v) => idx32.extend(v.iter().map(|&i| i as u32)),
                Indices::U32(v) => idx32.extend_from_slice(v),
            }
            let [ox, oy, oz] = vertex_pack::section_offset(item.pos, camera);
            batch.commands.push(DrawIndexedIndirect {
                index_count: mesh.index_count(),
                instance_count: 1,
                first_index,
                base_vertex: batch.vertices.len() as i32,
                first_instance: batch.origins.len() as u32,
            });
            batch.origins.push([ox, oy, oz, 0.0]);
            batch.vertices.extend_from_slice(&mesh.vertices);
        }
        batch.indices = if all_u16 { Indices::U16(idx16) } else { Indices::U32(idx32) };
        batch
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct BatchPlan {
        pub opaque: MaterialBatch,
        pub translucent: MaterialBatch,
        // Batching option on: one multi-draw per material. Off: one draw per section and material.
        pub batched: bool,
        pub draw_calls_unbatched: u32,
        pub draw_calls: u32,
    }

    impl BatchPlan {
        pub fn draw_calls_saved(&self) -> u32 {
            self.draw_calls_unbatched.saturating_sub(self.draw_calls)
        }
    }

    // Collects the visible sections of a frame. Opaque draws go front to back (early depth rejection),
    // translucent ones back to front (correct blending).
    pub struct DrawBatcher<'a> {
        camera: [f64; 3],
        opaque: Vec<Item<'a>>,
        translucent: Vec<Item<'a>>,
    }

    impl<'a> DrawBatcher<'a> {
        pub fn new(camera: [f64; 3]) -> Self {
            Self { camera, opaque: Vec::new(), translucent: Vec::new() }
        }

        pub fn add(&mut self, pos: [i32; 3], mesh: &'a MaterialMesh) {
            let center = |a: usize| pos[a] as f64 * 16.0 + 8.0 - self.camera[a];
            let dist2 = center(0) * center(0) + center(1) * center(1) + center(2) * center(2);
            if !mesh.opaque.is_empty() {
                self.opaque.push(Item { pos, dist2, mesh: &mesh.opaque });
            }
            if !mesh.translucent.is_empty() {
                self.translucent.push(Item { pos, dist2, mesh: &mesh.translucent });
            }
        }

        pub fn build(mut self, batched: bool) -> BatchPlan {
            self.opaque.sort_by(|a, b| a.dist2.total_cmp(&b.dist2).then(a.pos.cmp(&b.pos)));
            self.translucent.sort_by(|a, b| b.dist2.total_cmp(&a.dist2).then(a.pos.cmp(&b.pos)));
            let opaque = assemble(self.camera, &self.opaque);
            let translucent = assemble(self.camera, &self.translucent);
            let unbatched = (opaque.commands.len() + translucent.commands.len()) as u32;
            let calls = if batched {
                (!opaque.is_empty()) as u32 + (!translucent.is_empty()) as u32
            } else {
                unbatched
            };
            BatchPlan { opaque, translucent, batched, draw_calls_unbatched: unbatched, draw_calls: calls }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Engine facade: what the mesher and the camera code call
// ---------------------------------------------------------------------------------------------
pub mod engine {
    use super::config;
    use super::draw_batcher::{self, BatchPlan, DrawBatcher, MaterialMesh};
    use super::face_cull::{self, Execution, FaceMask, SectionJob};
    use super::frustum::{self, CullParams, Frustum};
    use super::greedy_mesh::{self, GreedyMesh, MeshJob};
    use super::lod_mesher;
    use super::mesh_cache::{self, MeshCache};
    use super::section::BlockProps;
    use super::stats;
    use super::vertex_pack::{self, PackedMesh};
    use rayon::prelude::*;
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    // Sections kept in the mesh cache.
    const CACHE_CAPACITY: usize = 16384;

    // A private rayon pool: the game's own threads are never starved or reconfigured.
    fn pool() -> Option<&'static rayon::ThreadPool> {
        static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
        POOL.get_or_init(|| {
            let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
            rayon::ThreadPoolBuilder::new()
                .num_threads(cores.saturating_sub(1).max(1))
                .thread_name(|i| format!("hro-worker-{i}"))
                .build()
                .ok()
        })
        .as_ref()
    }

    // Runs `work` on the private pool (or on the caller if the pool could not be built).
    fn run<R: Send>(work: impl FnOnce() -> R + Send) -> R {
        match pool() {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }

    fn lock_cache() -> MutexGuard<'static, MeshCache> {
        static CACHE: OnceLock<Mutex<MeshCache>> = OnceLock::new();
        CACHE
            .get_or_init(|| Mutex::new(MeshCache::new(CACHE_CAPACITY)))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn cache_len() -> usize {
        lock_cache().len()
    }

    // Forget every cached mesh (resource pack reload, block property changes ...).
    pub fn clear_mesh_cache() {
        lock_cache().clear();
    }

    // A section changed: rebuild it and its six neighbours. Returns how many meshes were dropped.
    pub fn invalidate_section(pos: [i32; 3]) -> usize {
        lock_cache().invalidate_around(pos)
    }

    // A block was broken or placed at these world coordinates.
    pub fn on_block_changed(block: [i32; 3]) -> usize {
        lock_cache().invalidate_block(block)
    }

    // Hidden-face culling for a batch of sections; honours the options and feeds the HUD counters.
    pub fn cull_faces(jobs: &[SectionJob<'_>], props: &BlockProps) -> Vec<FaceMask> {
        let masks: Vec<FaceMask> = if !config::enabled(config::FACE_CULLING) {
            jobs.iter().map(|job| FaceMask::all_visible(job.section)).collect()
        } else if config::enabled(config::PARALLEL) {
            run(|| face_cull::cull_sections(jobs, props))
        } else {
            jobs.iter()
                .map(|job| face_cull::compute_mask(job.section, &job.neighbors, props, Execution::Sequential))
                .collect()
        };
        let possible: u64 = masks.iter().map(|m| m.possible_faces() as u64).sum();
        let hidden: u64 = masks.iter().map(|m| m.hidden_faces() as u64).sum();
        stats::record_faces(possible, hidden);
        masks
    }

    // Frustum culling for section positions; honours the options and feeds the HUD counters.
    pub fn visible_sections(frustum: &Frustum, positions: &[[i32; 3]], params: &CullParams) -> Vec<bool> {
        if !config::enabled(config::FRUSTUM_CULLING) {
            return vec![true; positions.len()];
        }
        let flags = if config::enabled(config::PARALLEL) {
            run(|| frustum::visible_sections(frustum, positions, params, true))
        } else {
            frustum::visible_sections(frustum, positions, params, false)
        };
        let culled = flags.iter().filter(|&&visible| !visible).count() as u64;
        stats::record_sections(positions.len() as u64, culled);
        flags
    }

    struct Built {
        mesh: PackedMesh,
        possible: u32,
        visible: u32,
        quads: u32,
        lod: bool,
    }

    // The LOD level this job is meshed at (0 when the option is off).
    fn effective_lod(job: &MeshJob<'_>) -> u8 {
        if config::enabled(config::DISTANCE_LOD) { job.lod.min(lod_mesher::MAX_LEVEL) } else { 0 }
    }

    // LOD level for a section at `section` seen from the camera's section (honours the options).
    pub fn lod_level(section: [i32; 3], camera_section: [i32; 3]) -> u8 {
        if !config::enabled(config::DISTANCE_LOD) {
            return 0;
        }
        let d = [0usize, 1, 2].map(|a| (section[a] - camera_section[a]) as f32);
        let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        lod_mesher::level_for(distance, config::lod_distance() as u32)
    }

    fn mesh_one(job: &MeshJob<'_>, props: &BlockProps, greedy: bool, cull: bool, smooth: bool, exec: Execution) -> Built {
        let mask = if cull {
            face_cull::compute_mask(job.section, &job.neighbors, props, exec)
        } else {
            FaceMask::all_visible(job.section)
        };
        let lod = effective_lod(job);
        let mesh = if lod > 0 {
            // Far section: coarse grid, no AO. `source_faces` keeps the full-detail count for the HUD.
            let mut coarse = lod_mesher::mesh_section(job.section, &job.neighbors, props, job.light, lod);
            coarse.source_faces = mask.visible_faces;
            coarse
        } else {
            let ao = smooth.then(|| greedy_mesh::AoContext { nb: job.neighbors, props });
            if greedy {
                greedy_mesh::mesh_from_mask_ao(job.section, &mask, job.light, exec, ao)
            } else {
                GreedyMesh::from_faces_ao(&mask, job.section, job.light, ao)
            }
        };
        Built {
            mesh: vertex_pack::pack_mesh(&mesh),
            possible: mask.possible_faces(),
            visible: mask.visible_faces,
            quads: mesh.quad_count(),
            lod: lod > 0,
        }
    }

    // The mesher entry point: one packed mesh per job, in order.
    //   Greedy meshing ON : hidden faces culled (if enabled), then coplanar faces merged into quads.
    //   Greedy meshing OFF: plain face culling (or vanilla when that is OFF too), one quad per face.
    //   Mesh caching ON   : unchanged sections come straight from the cache.
    pub fn build_meshes(jobs: &[MeshJob<'_>], props: &BlockProps) -> Vec<Arc<PackedMesh>> {
        let greedy = config::enabled(config::GREEDY_MESHING);
        let cull = config::enabled(config::FACE_CULLING);
        let parallel = config::enabled(config::PARALLEL);
        let caching = config::enabled(config::MESH_CACHING);
        let smooth = config::enabled(config::SMOOTH_LIGHTING);
        // Cache key part: everything that changes the mesh of a section (the LOD level is per section).
        let mode_of = |job: &MeshJob<'_>| -> u8 {
            (greedy as u8) | ((cull as u8) << 1) | ((smooth as u8) << 2) | (effective_lod(job) << 3)
        };

        let mut out: Vec<Option<Arc<PackedMesh>>> = vec![None; jobs.len()];
        let mut versions: Vec<u64> = Vec::new();
        let mut missing: Vec<usize> = Vec::new();

        if caching {
            let version_of = |job: &MeshJob<'_>| job.version.unwrap_or_else(|| mesh_cache::auto_version(job));
            versions = if parallel {
                run(|| jobs.par_iter().map(version_of).collect())
            } else {
                jobs.iter().map(version_of).collect()
            };
            let mut cache = lock_cache();
            for (i, job) in jobs.iter().enumerate() {
                match cache.get(job.pos, versions[i], mode_of(job)) {
                    Some(mesh) => out[i] = Some(mesh),
                    None => missing.push(i),
                }
            }
        } else {
            missing.extend(0..jobs.len());
            let mut cache = lock_cache();
            if !cache.is_empty() {
                cache.clear();
            }
        }

        let built: Vec<Built> = if parallel {
            run(|| {
                missing
                    .par_iter()
                    .map(|&i| mesh_one(&jobs[i], props, greedy, cull, smooth, Execution::Sequential))
                    .collect()
            })
        } else {
            missing
                .iter()
                .map(|&i| mesh_one(&jobs[i], props, greedy, cull, smooth, Execution::Sequential))
                .collect()
        };

        let (mut possible, mut visible, mut quads, mut lod_sections) = (0u64, 0u64, 0u64, 0u64);
        {
            let mut cache = if caching { Some(lock_cache()) } else { None };
            for (&i, b) in missing.iter().zip(built) {
                possible += b.possible as u64;
                visible += b.visible as u64;
                quads += b.quads as u64;
                lod_sections += b.lod as u64;
                let mesh = Arc::new(b.mesh);
                if let Some(cache) = cache.as_mut() {
                    cache.insert(jobs[i].pos, versions[i], mode_of(&jobs[i]), Arc::clone(&mesh));
                }
                out[i] = Some(mesh);
            }
        }

        stats::record_faces(possible, possible.saturating_sub(visible));
        stats::record_quads(visible, quads);
        stats::record_polygons(possible * 2, quads * 2);
        stats::record_lod(lod_sections);
        if caching {
            stats::record_cache((jobs.len() - missing.len()) as u64, missing.len() as u64);
        }
        out.into_iter().map(|m| m.unwrap_or_default()).collect()
    }

    // v3: one frame's draw plan. Splits every mesh by material (do it once per upload in real code),
    // sorts opaque front-to-back / translucent back-to-front and builds the indirect draw buffers.
    // With the Draw batching option OFF the plan holds the same commands but `draw_calls` counts one
    // call per section and material, so the HUD shows what batching saves.
    pub fn plan_draws(camera: [f64; 3], meshes: &[([i32; 3], Arc<PackedMesh>)], props: &BlockProps) -> BatchPlan {
        let batched = config::enabled(config::DRAW_BATCHING);
        let split = |(_, mesh): &([i32; 3], Arc<PackedMesh>)| draw_batcher::split_material(mesh, props);
        let parts: Vec<MaterialMesh> = if config::enabled(config::PARALLEL) {
            run(|| meshes.par_iter().map(split).collect())
        } else {
            meshes.iter().map(split).collect()
        };
        let mut batcher = DrawBatcher::new(camera);
        for ((pos, _), part) in meshes.iter().zip(&parts) {
            batcher.add(*pos, part);
        }
        let plan = batcher.build(batched);
        stats::record_draws(plan.draw_calls_unbatched as u64, plan.draw_calls as u64);
        plan
    }
}

// ---------------------------------------------------------------------------------------------
// Glue for the mixin hooks (kept here so it can be unit tested)
// ---------------------------------------------------------------------------------------------

// Called by the frame hook: loads the options once, tracks frame time, closes the frame's counters.
pub fn on_frame(elapsed: Duration, read: impl Fn(&str) -> Option<String>) {
    config::sync(read);
    stats::record_frame(elapsed);
    stats::roll();
}

// One ON/OFF button per toggle, then the LOD distance button (it cycles through config::LOD_CHOICES).
pub fn settings_buttons() -> Vec<String> {
    let mut buttons: Vec<String> = (0..config::TOGGLES.len()).map(config::label).collect();
    buttons.push(config::lod_label());
    buttons
}

// A click on any settings button: the (key, value) to keep in the game's settings.
pub fn flip_any(button: usize) -> Option<(&'static str, &'static str)> {
    if button < config::TOGGLES.len() {
        return flip(button).map(|(key, on)| (key, config::stored(on)));
    }
    (button == config::TOGGLES.len()).then(|| (config::LOD_KEY, config::cycle_lod_distance()))
}

// A click on settings button `button`: flips the option; returns the (key, new value) to keep.
pub fn flip(button: usize) -> Option<(&'static str, bool)> {
    let (key, _) = *config::TOGGLES.get(button)?;
    let on = !config::enabled(button);
    config::set(button, on);
    Some((key, on))
}

// The active meshing strategy: Greedy meshing > Face culling > Vanilla.
pub fn mode_name() -> &'static str {
    if config::enabled(config::GREEDY_MESHING) {
        "Greedy meshing"
    } else if config::enabled(config::FACE_CULLING) {
        "Face culling"
    } else {
        "Vanilla"
    }
}

pub fn hud_lines(fps: f32) -> Vec<String> {
    let s = stats::snapshot();
    vec![
        format!("{NAME} {VERSION}"),
        format!("{fps:.0} FPS ({:.1} ms)", s.frame_ms),
        format!(
            "Sections culled: {}/{} ({:.0}%)",
            s.sections_culled,
            s.sections_tested,
            stats::percent(s.sections_culled, s.sections_tested)
        ),
        format!(
            "Faces hidden: {}/{} ({:.0}%)",
            s.faces_hidden,
            s.faces_possible,
            stats::percent(s.faces_hidden, s.faces_possible)
        ),
        format!("Mesher: {}", mode_name()),
        format!(
            "Quads merged: {} -> {} (-{:.0}%)",
            s.quads_source,
            s.quads_merged,
            stats::percent(s.quads_source.saturating_sub(s.quads_merged), s.quads_source)
        ),
        format!(
            "Mesh cache: {} hit / {} miss ({:.0}%), {} cached",
            s.cache_hits,
            s.cache_misses,
            stats::percent(s.cache_hits, s.cache_hits + s.cache_misses),
            engine::cache_len()
        ),
        format!(
            "Smooth light: {} | LOD: {} ({} ch) | Batch: {}",
            on_off(config::SMOOTH_LIGHTING),
            on_off(config::DISTANCE_LOD),
            config::lod_distance(),
            on_off(config::DRAW_BATCHING)
        ),
        format!(
            "Polygons saved: {:.0}% ({} -> {} tris)",
            stats::percent(s.tris_baseline.saturating_sub(s.tris_drawn), s.tris_baseline),
            s.tris_baseline,
            s.tris_drawn
        ),
        format!(
            "Draw calls: {} (-{:.0}%), LOD sections: {}",
            s.draws,
            stats::percent(s.draws_unbatched.saturating_sub(s.draws), s.draws_unbatched),
            s.lod_sections
        ),
    ]
}

fn on_off(option: usize) -> &'static str {
    if config::enabled(option) { "ON" } else { "OFF" }
}

#[cfg(test)]
mod tests {
    use super::face_cull::*;
    use super::frustum::*;
    use super::section::*;
    use super::*;

    const STONE: BlockId = 1;
    const GLASS: BlockId = 2;

    fn props() -> BlockProps {
        let mut p = BlockProps::with_opaque([STONE]);
        p.set_cull_same(GLASS, true);
        p
    }

    fn seq(section: &Section, nb: &Neighbors<'_>) -> FaceMask {
        compute_mask(section, nb, &props(), Execution::Sequential)
    }

    #[test]
    fn air_section_has_no_faces() {
        let mask = seq(&Section::empty(), &Neighbors::default());
        assert!(mask.is_empty());
        assert_eq!(mask.blocks, 0);
    }

    #[test]
    fn lone_block_shows_all_six_faces() {
        let mut s = Section::empty();
        s.set(5, 5, 5, STONE);
        let mask = seq(&s, &Neighbors::default());
        assert_eq!(mask.visible_faces, 6);
        assert_eq!(mask.faces_at(5, 5, 5), 0b11_1111);
        assert_eq!(mask.vertex_count(), 24);
        assert_eq!(mask.index_count(), 36);
    }

    #[test]
    fn touching_blocks_hide_the_shared_face() {
        let mut s = Section::empty();
        s.set(5, 5, 5, STONE);
        s.set(6, 5, 5, STONE);
        let mask = seq(&s, &Neighbors::default());
        assert_eq!(mask.visible_faces, 10);
        assert_eq!(mask.faces_at(5, 5, 5) & Face::PosX.bit(), 0);
        assert_eq!(mask.faces_at(6, 5, 5) & Face::NegX.bit(), 0);
        assert_eq!(mask.hidden_faces(), 2);
    }

    #[test]
    fn solid_cube_keeps_only_the_shell() {
        let s = Section::filled(STONE);
        // Unknown neighbours: all 6 * 256 border faces stay.
        assert_eq!(seq(&s, &Neighbors::default()).visible_faces, 6 * 256);
        // Solid neighbours on every side: nothing is visible.
        let solid = Section::filled(STONE);
        let nb = Face::ALL.iter().fold(Neighbors::default(), |n, &f| n.with(f, &solid));
        assert!(seq(&s, &nb).is_empty());
    }

    #[test]
    fn border_faces_follow_the_neighbour_section() {
        let mut s = Section::empty();
        s.set(15, 3, 3, STONE);
        let solid = Section::filled(STONE);
        let air = Section::empty();
        let hidden = seq(&s, &Neighbors::default().with(Face::PosX, &solid));
        assert_eq!(hidden.faces_at(15, 3, 3) & Face::PosX.bit(), 0);
        let shown = seq(&s, &Neighbors::default().with(Face::PosX, &air));
        assert_ne!(shown.faces_at(15, 3, 3) & Face::PosX.bit(), 0);
    }

    #[test]
    fn same_glass_hides_but_glass_next_to_stone_does_not_show_stone_side() {
        let mut s = Section::empty();
        s.set(1, 1, 1, GLASS);
        s.set(2, 1, 1, GLASS);
        s.set(1, 1, 3, STONE);
        s.set(1, 1, 4, GLASS);
        let mask = seq(&s, &Neighbors::default());
        assert_eq!(mask.faces_at(1, 1, 1) & Face::PosX.bit(), 0);
        assert_eq!(mask.faces_at(2, 1, 1) & Face::NegX.bit(), 0);
        // Glass against stone: the glass face towards the stone is hidden, the stone face is not.
        assert_eq!(mask.faces_at(1, 1, 4) & Face::NegZ.bit(), 0);
        assert_ne!(mask.faces_at(1, 1, 3) & Face::PosZ.bit(), 0);
    }

    fn noisy_section(seed: u32) -> Section {
        let mut state = seed;
        let blocks = (0..VOLUME)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                match (state >> 24) % 5 {
                    0 | 1 => AIR,
                    2 | 3 => STONE,
                    _ => GLASS,
                }
            })
            .collect();
        Section::from_blocks(blocks).unwrap()
    }

    #[test]
    fn parallel_matches_sequential() {
        let s = noisy_section(7);
        let n = noisy_section(99);
        let nb = Neighbors::default().with(Face::NegY, &n).with(Face::PosZ, &n);
        let a = compute_mask(&s, &nb, &props(), Execution::Sequential);
        let b = compute_mask(&s, &nb, &props(), Execution::Parallel);
        assert_eq!(a.bits(), b.bits());
        assert_eq!((a.blocks, a.visible_faces), (b.blocks, b.visible_faces));
        assert!(a.hidden_faces() > 0);
    }

    #[test]
    fn batch_matches_single_and_packing_is_consistent() {
        let sections: Vec<Section> = (1..6).map(noisy_section).collect();
        let jobs: Vec<SectionJob<'_>> = sections
            .iter()
            .enumerate()
            .map(|(i, s)| SectionJob { pos: [i as i32, 0, 0], section: s, neighbors: Neighbors::default() })
            .collect();
        let masks = cull_sections(&jobs, &props());
        for (job, mask) in jobs.iter().zip(&masks) {
            let single = seq(job.section, &job.neighbors);
            assert_eq!(single.bits(), mask.bits());
            let packed = mask.pack_faces(job.section);
            assert_eq!(packed.len() as u32, mask.visible_faces);
        }
    }

    #[test]
    fn packed_face_decodes() {
        let mut s = Section::empty();
        s.set(3, 9, 12, STONE);
        let packed = seq(&s, &Neighbors::default()).pack_faces(&s);
        assert_eq!(packed.len(), 6);
        let p = packed[3]; // Face::PosY
        assert_eq!((p & 15, (p >> 4) & 15, (p >> 8) & 15), (3, 9, 12));
        assert_eq!((p >> 12) & 15, Face::PosY as u32);
        assert_eq!(p >> 16, STONE as u32);
    }

    fn camera_frustum() -> (Frustum, Mat4) {
        let eye = Vec3::new(0.0, 0.0, 0.0);
        let view = Mat4::look_to_rh(eye, Vec3::NEG_Z, Vec3::Y);
        let proj = Mat4::perspective_rh(70f32.to_radians(), 16.0 / 9.0, 0.05, 256.0);
        let vp = proj * view;
        (Frustum::from_view_proj(vp, DepthRange::ZeroToOne), vp)
    }

    #[test]
    fn frustum_accepts_in_front_and_rejects_behind_side_and_far() {
        let (f, _) = camera_frustum();
        let at = |c: Vec3| Aabb::new(c - Vec3::splat(8.0), c + Vec3::splat(8.0));
        assert!(f.is_visible(&at(Vec3::new(0.0, 0.0, -50.0))));
        assert!(!f.is_visible(&at(Vec3::new(0.0, 0.0, 50.0))));
        assert!(!f.is_visible(&at(Vec3::new(500.0, 0.0, -50.0))));
        assert!(!f.is_visible(&at(Vec3::new(0.0, 0.0, -1000.0))));
        assert_eq!(f.test_aabb(&at(Vec3::new(0.0, 0.0, -100.0))), Intersection::Inside);
        // A box straddling the view edge intersects.
        assert_eq!(f.test_aabb(&at(Vec3::new(60.0, 0.0, -50.0))), Intersection::Intersecting);
    }

    #[test]
    fn frustum_matches_projected_corners() {
        // Cross-check against projecting the box corners with the matrix.
        let (f, vp) = camera_frustum();
        for x in (-6..=6).map(|v| v as f32 * 30.0) {
            for y in (-3..=3).map(|v| v as f32 * 30.0) {
                for z in (-8..=2).map(|v| v as f32 * 40.0) {
                    let min = Vec3::new(x, y, z);
                    let aabb = Aabb::new(min, min + Vec3::splat(16.0));
                    let clip: Vec<Vec4> = (0..8)
                        .map(|i| {
                            let c = Vec3::new(
                                if i & 1 == 0 { aabb.min.x } else { aabb.max.x },
                                if i & 2 == 0 { aabb.min.y } else { aabb.max.y },
                                if i & 4 == 0 { aabb.min.z } else { aabb.max.z },
                            );
                            vp * c.extend(1.0)
                        })
                        .collect();
                    // If all corners are outside one clip plane the box is certainly outside.
                    let outside_one_plane = clip.iter().all(|c| c.x < -c.w)
                        || clip.iter().all(|c| c.x > c.w)
                        || clip.iter().all(|c| c.y < -c.w)
                        || clip.iter().all(|c| c.y > c.w)
                        || clip.iter().all(|c| c.z < 0.0)
                        || clip.iter().all(|c| c.z > c.w);
                    if outside_one_plane {
                        assert!(!f.is_visible(&aabb), "box {min:?} must be culled");
                    }
                }
            }
        }
    }

    #[test]
    fn batch_visibility_and_distance_limit() {
        let (f, _) = camera_frustum();
        let positions = [[0, 0, -4], [0, 0, 4], [100, 0, -4], [0, 0, -12]];
        let mut params = CullParams::new(Vec3::ZERO);
        let seq_flags = visible_sections(&f, &positions, &params, false);
        assert_eq!(seq_flags, vec![true, false, false, true]);
        assert_eq!(seq_flags, visible_sections(&f, &positions, &params, true));
        params.max_distance = 100.0;
        assert_eq!(visible_sections(&f, &positions, &params, false), vec![true, false, false, false]);
    }

    #[test]
    fn camera_relative_matrices_work() {
        let camera = Vec3::new(1000.0, 64.0, 1000.0);
        let view = Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let proj = Mat4::perspective_rh(70f32.to_radians(), 1.5, 0.05, 256.0);
        let f = Frustum::from_view_proj(proj * view, DepthRange::ZeroToOne);
        let mut params = CullParams::new(camera);
        params.camera_relative = true;
        // Section ahead of the camera (towards -Z) vs. behind it.
        let ahead = [62, 4, 55];
        let behind = [62, 4, 70];
        assert_eq!(visible_sections(&f, &[ahead, behind], &params, false), vec![true, false]);
    }

    #[test]
    fn greedy_merges_a_solid_cube_into_six_quads() {
        let s = Section::filled(STONE);
        let mesh = greedy_mesh::mesh_section(&s, &Neighbors::default(), &props(), None, true, Execution::Parallel);
        assert_eq!(mesh.quad_count(), 6);
        assert_eq!(mesh.source_faces, 6 * 256);
        assert!(mesh.quads.iter().all(|q| q.w == 16 && q.h == 16));
        assert_eq!(mesh.vertex_count(), 24);
        assert_eq!(mesh.saved_vertices(), 6 * 256 * 4 - 24);
    }

    #[test]
    fn greedy_keeps_different_blocks_apart_and_covers_every_face() {
        let mut s = Section::empty();
        for y in 0..SIZE {
            for z in 0..SIZE {
                for x in 0..SIZE {
                    s.set(x, y, z, if x < 8 { STONE } else { 3 });
                }
            }
        }
        let seq = greedy_mesh::mesh_section(&s, &Neighbors::default(), &props(), None, true, Execution::Sequential);
        let par = greedy_mesh::mesh_section(&s, &Neighbors::default(), &props(), None, true, Execution::Parallel);
        assert_eq!(seq.quads, par.quads);
        assert_eq!(seq.quad_count(), 11);
        assert_eq!(seq.quads.iter().map(|q| q.area()).sum::<u32>(), seq.source_faces);
    }

    #[test]
    fn greedy_splits_on_different_light() {
        let s = Section::filled(STONE);
        let mut light = vec![0u8; VOLUME];
        for y in 0..SIZE {
            for z in 0..SIZE {
                for x in 0..SIZE {
                    light[index(x, y, z)] = if x < 8 { 0x0F } else { 0xF0 };
                }
            }
        }
        let mesh = greedy_mesh::mesh_section(&s, &Neighbors::default(), &props(), Some(&light), true, Execution::Sequential);
        // Top, bottom, front and back faces each split in two by the light boundary.
        assert_eq!(mesh.quad_count(), 2 * 4 + 2);
        assert_eq!(mesh.quads.iter().map(|q| q.area()).sum::<u32>(), 6 * 256);
    }

    #[test]
    fn plain_faces_match_greedy_coverage() {
        let mut s = Section::empty();
        s.set(1, 1, 1, STONE);
        s.set(2, 1, 1, STONE);
        let mask = compute_mask(&s, &Neighbors::default(), &props(), Execution::Sequential);
        let plain = greedy_mesh::GreedyMesh::from_faces(&mask, &s, None);
        let greedy = greedy_mesh::mesh_from_mask(&s, &mask, None, Execution::Sequential);
        assert_eq!(plain.quad_count(), 10);
        assert_eq!(greedy.quad_count(), 6);
        assert_eq!(plain.quads.iter().map(|q| q.area()).sum::<u32>(), greedy.quads.iter().map(|q| q.area()).sum::<u32>());
    }

    #[test]
    fn quad_geometry_faces_outwards() {
        let q = greedy_mesh::Quad { x: 3, y: 4, z: 5, face: Face::PosY, w: 2, h: 3, block: 1, light: 0, ao: [0; 4], corner_light: [0; 4] };
        let c = q.corners();
        // The +Y face lies on the block's top line, spans 2 along Z (u) and 3 along X (v).
        assert!(c.iter().all(|p| p[1] == 5));
        assert_eq!(c[0], [3, 5, 5]);
        assert_eq!(c[2], [6, 5, 7]);
        assert_eq!(q.uvs()[2], [2, 3]);
        let neg = greedy_mesh::quad_indices(Face::NegY, 8);
        assert_eq!(neg, [8, 10, 9, 8, 11, 10]);
    }

    #[test]
    fn vertex_pack_round_trips() {
        let v = vertex_pack::Vertex { pos: [16, 0, 7], face: 5, corner: 3, uv: [16, 9], light: 0xAB, block: 0xBEEF, ao: 2 };
        assert_eq!(vertex_pack::unpack(vertex_pack::pack(v)), v);
        let packed = vertex_pack::pack_compact([16, 2, 9], 4, 1, 0xC3);
        assert_eq!(vertex_pack::unpack_compact(packed), ([16, 2, 9], 4, 1, 0xC3));
        assert_eq!(vertex_pack::section_offset([100, 4, -3], [1600.5, 64.0, -48.0]), [-0.5, 0.0, 0.0]);
    }

    #[test]
    fn packed_mesh_is_small() {
        let s = Section::filled(STONE);
        let mesh = greedy_mesh::mesh_section(&s, &Neighbors::default(), &props(), None, true, Execution::Sequential);
        let packed = vertex_pack::pack_mesh(&mesh);
        assert_eq!(packed.vertex_count(), 24);
        assert_eq!(packed.index_count(), 36);
        assert!(packed.indices.is_u16());
        assert_eq!(packed.vram_bytes(), 24 * 8 + 36 * 2);
        assert!(packed.vram_bytes() * 4 < packed.legacy_bytes());
        assert_eq!(packed.vertex_bytes().len(), 24 * 8);
        assert_eq!(packed.index_bytes().len(), 36 * 2);
        let first = vertex_pack::unpack(packed.vertices[0]);
        assert_eq!(first.block, STONE as u16);
    }

    #[test]
    fn mesh_cache_hits_misses_and_invalidation() {
        use mesh_cache::MeshCache;
        use vertex_pack::PackedMesh;
        let mesh = std::sync::Arc::new(PackedMesh::default());
        let mut c = MeshCache::new(8);
        c.insert([0, 0, 0], 1, 0, mesh.clone());
        assert!(c.get([0, 0, 0], 1, 0).is_some());
        assert!(c.get([0, 0, 0], 1, 1).is_none());
        assert!(c.is_empty(), "a stale entry is dropped");
        assert_eq!((c.hits, c.misses), (1, 1));

        c.insert([0, 0, 0], 1, 0, mesh.clone());
        c.insert([-1, 0, 0], 1, 0, mesh.clone());
        c.insert([5, 5, 5], 1, 0, mesh.clone());
        // Block at x = 0 (a border): its section and the -X neighbour are dropped.
        assert_eq!(c.invalidate_block([0, 5, 5]), 2);
        assert_eq!(c.len(), 1);
        assert_eq!(c.invalidate_block([-1, 0, 0]), 0);
        assert_eq!(c.invalidate_around([5, 5, 5]), 1);
        assert!(c.is_empty());

        // Least recently used entries go first once the capacity is exceeded.
        for i in 0..9 {
            c.insert([i, 0, 0], 1, 0, mesh.clone());
        }
        assert!(c.len() <= 8);
        assert!(c.get([8, 0, 0], 1, 0).is_some());
    }

    #[test]
    fn content_versions_follow_the_blocks() {
        let a = Section::filled(STONE);
        let mut b = a.clone();
        assert_eq!(mesh_cache::content_hash(&a), mesh_cache::content_hash(&b));
        b.set(3, 3, 3, GLASS);
        assert_ne!(mesh_cache::content_hash(&a), mesh_cache::content_hash(&b));
        assert_ne!(mesh_cache::combine(1, &[2, 3]), mesh_cache::combine(1, &[3, 2]));
    }

    #[test]
    fn reversed_z_frustum_matches_standard() {
        let view = Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(70f32.to_radians(), 16.0 / 9.0, 0.05);
        let f = Frustum::from_view_proj(proj * view, DepthRange::ReversedZ);
        let params = CullParams::new(Vec3::ZERO);
        assert_eq!(visible_sections(&f, &[[0, 0, -4], [0, 0, 4], [100, 0, -4]], &params, false), vec![true, false, false]);
    }


    #[test]
    fn vertex_ao_counts_the_three_neighbours_of_each_corner() {
        let mut s = Section::empty();
        for x in 0..16 {
            for z in 0..16 {
                s.set(x, 0, z, STONE);
            }
        }
        s.set(8, 1, 8, STONE);
        let p = props();
        let ctx = greedy_mesh::AoContext { nb: Neighbors::default(), props: &p };
        let shade = greedy_mesh::face_shade(&s, &ctx, None, Face::PosY, [7, 0, 8], 0);
        assert_eq!(shade.ao, [0, 0, 1, 1]);
        // Two solid sides darken the corner completely.
        s.set(7, 1, 9, STONE);
        let shade = greedy_mesh::face_shade(&s, &ctx, None, Face::PosY, [7, 0, 8], 0);
        assert_eq!(shade.ao, [0, 1, 3, 1]);
        // Far from the pillar nothing is shaded.
        let open = greedy_mesh::face_shade(&s, &ctx, None, Face::PosY, [2, 0, 2], 0);
        assert!(open.is_flat());
    }

    #[test]
    fn smooth_lighting_averages_light_and_splits_only_shaded_cells() {
        let mut s = Section::empty();
        for x in 0..16 {
            for z in 0..16 {
                s.set(x, 0, z, STONE);
            }
        }
        s.set(8, 1, 8, STONE);
        let p = props();
        let mask = seq(&s, &Neighbors::default());
        let flat = greedy_mesh::mesh_from_mask(&s, &mask, None, Execution::Sequential);
        let ctx = greedy_mesh::AoContext { nb: Neighbors::default(), props: &p };
        let smooth = greedy_mesh::mesh_from_mask_ao(&s, &mask, None, Execution::Sequential, Some(ctx));
        assert!(smooth.quad_count() > flat.quad_count());
        let packed = vertex_pack::pack_mesh(&smooth);
        assert!(packed.vertices.iter().any(|&v| vertex_pack::unpack(v).ao > 0));
        assert_eq!(packed.vertex_count(), smooth.vertex_count());
        // The covered area stays the same: only the split changes.
        assert_eq!(
            flat.quads.iter().map(|q| q.area()).sum::<u32>(),
            smooth.quads.iter().map(|q| q.area()).sum::<u32>()
        );
        // Light: a dark and a bright cell next to the face's front cell average out.
        let mut light = vec![0xF0u8; VOLUME];
        light[index(7, 1, 8)] = 0x00;
        let shade = greedy_mesh::face_shade(&s, &ctx, Some(&light), Face::PosY, [7, 0, 8], 0xF0);
        assert!(shade.light.iter().any(|&l| l != 0xF0));
        assert!(shade.light.iter().all(|&l| l >> 4 <= 15));
    }

    #[test]
    fn ao_diagonal_flip_keeps_triangles_valid() {
        assert_eq!(greedy_mesh::quad_indices_ao(Face::PosY, 4, [0; 4]), greedy_mesh::quad_indices(Face::PosY, 4));
        assert_eq!(greedy_mesh::quad_indices_ao(Face::PosY, 0, [3, 0, 0, 0]), [1, 2, 3, 1, 3, 0]);
        assert_eq!(greedy_mesh::quad_indices_ao(Face::NegY, 0, [3, 0, 0, 0]), [1, 3, 2, 1, 0, 3]);
    }

    #[test]
    fn lod_levels_follow_the_distance() {
        assert_eq!(lod_mesher::level_for(3.0, 8), 0);
        assert_eq!(lod_mesher::level_for(8.0, 8), 1);
        assert_eq!(lod_mesher::level_for(17.0, 8), 2);
        assert_eq!(lod_mesher::level_for(200.0, 8), lod_mesher::MAX_LEVEL);
    }

    #[test]
    fn lod_merges_a_cube_and_reduces_noise() {
        let p = props();
        let cube = Section::filled(STONE);
        for level in 1..=3 {
            let mesh = lod_mesher::mesh_section(&cube, &Neighbors::default(), &p, None, level);
            assert_eq!(mesh.quad_count(), 6, "level {level}");
            assert!(mesh.quads.iter().all(|q| q.area() == 256));
            assert!(mesh.quads.iter().all(|q| q.corners().iter().all(|c| c.iter().all(|&v| v <= 16))));
        }
        // A solid neighbour hides the shared side.
        let solid = Section::filled(STONE);
        let nb = Neighbors::default().with(Face::PosX, &solid);
        assert_eq!(lod_mesher::mesh_section(&cube, &nb, &p, None, 2).quad_count(), 5);
        let noisy = noisy_section(7);
        let mask = seq(&noisy, &Neighbors::default());
        let full = greedy_mesh::mesh_from_mask(&noisy, &mask, None, Execution::Sequential);
        let coarse = lod_mesher::mesh_section(&noisy, &Neighbors::default(), &p, None, 2);
        assert!(coarse.quad_count() < full.quad_count());
        // Same packing / shader path as the full detail mesh.
        assert_eq!(vertex_pack::pack_mesh(&coarse).vertex_count(), coarse.vertex_count());
    }

    #[test]
    fn batcher_splits_materials_and_builds_indirect_commands() {
        let p = props();
        let mut s = Section::empty();
        s.set(1, 1, 1, STONE);
        s.set(5, 5, 5, GLASS);
        let mask = seq(&s, &Neighbors::default());
        let mesh = vertex_pack::pack_mesh(&greedy_mesh::mesh_from_mask(&s, &mask, None, Execution::Sequential));
        let split = draw_batcher::split_material(&mesh, &p);
        assert_eq!(split.opaque.vertex_count(), 24);
        assert_eq!(split.translucent.vertex_count(), 24);
        assert_eq!(split.opaque.vertex_count() + split.translucent.vertex_count(), mesh.vertex_count());
        assert!(split.opaque.indices.is_u16());

        let mut batcher = draw_batcher::DrawBatcher::new([0.0, 0.0, 0.0]);
        batcher.add([5, 0, 0], &split);
        batcher.add([1, 0, 0], &split);
        let plan = batcher.build(true);
        assert_eq!(plan.opaque.commands.len(), 2);
        assert_eq!(plan.draw_calls_unbatched, 4);
        assert_eq!(plan.draw_calls, 2);
        assert_eq!(plan.draw_calls_saved(), 2);
        // Opaque: nearest first. Translucent: farthest first.
        assert_eq!(plan.opaque.origins[0][0], 16.0);
        assert_eq!(plan.translucent.origins[0][0], 80.0);
        let second = plan.opaque.commands[1];
        assert_eq!((second.first_index, second.base_vertex, second.first_instance), (36, 24, 1));
        assert_eq!(plan.opaque.vertices.len(), 48);
        assert_eq!(plan.opaque.command_bytes().len(), 2 * draw_batcher::COMMAND_STRIDE);
        assert_eq!(plan.opaque.index_bytes().len(), 72 * 2);
        assert_eq!(plan.opaque.origin_bytes().len(), 2 * 16);
        assert_eq!(plan.opaque.triangle_count(), 24);
        let unbatched = {
            let mut b = draw_batcher::DrawBatcher::new([0.0; 3]);
            b.add([0, 0, 0], &split);
            b.build(false)
        };
        assert_eq!(unbatched.draw_calls, 2);
    }

    #[test]
    fn v3_options_defaults_and_buttons() {
        assert_eq!(config::TOGGLES.len(), 9);
        assert_eq!(config::TOGGLES[config::SMOOTH_LIGHTING].0, "smooth_lighting");
        assert_eq!(config::TOGGLES[config::DISTANCE_LOD].0, "distance_lod");
        assert_eq!(config::TOGGLES[config::DRAW_BATCHING].0, "draw_batching");
        assert_eq!(settings_buttons().len(), config::TOGGLES.len() + 1);
        let last = settings_buttons().pop().unwrap_or_default();
        assert!(last.starts_with("LOD distance:"), "{last}");
        assert_eq!(VERSION, "3.0.0");
    }

    #[test]
    fn engine_facade_options_and_hud() {
        // The only test touching the global options/counters.
        let s = Section::filled(STONE);
        let jobs = [SectionJob { pos: [0, 0, 0], section: &s, neighbors: Neighbors::default() }];
        let p = props();

        config::set(config::FACE_CULLING, true);
        config::set(config::PARALLEL, true);
        let on = engine::cull_faces(&jobs, &p);
        assert_eq!(on[0].visible_faces, 6 * 256);
        assert_eq!(on[0].hidden_faces(), 4096 * 6 - 6 * 256);

        config::set(config::FACE_CULLING, false);
        let off = engine::cull_faces(&jobs, &p);
        assert_eq!(off[0].visible_faces, 4096 * 6);
        config::set(config::FACE_CULLING, true);

        let (f, _) = camera_frustum();
        config::set(config::FRUSTUM_CULLING, false);
        assert_eq!(engine::visible_sections(&f, &[[0, 0, 4]], &CullParams::new(Vec3::ZERO)), vec![true]);
        config::set(config::FRUSTUM_CULLING, true);
        assert_eq!(engine::visible_sections(&f, &[[0, 0, 4]], &CullParams::new(Vec3::ZERO)), vec![false]);

        on_frame(Duration::from_millis(8), |_| None);
        let lines = hud_lines(120.0);
        assert!(lines[2].starts_with("Sections culled: 1/1"), "{lines:?}");
        assert!(lines[3].starts_with("Faces hidden:"), "{lines:?}");


        // Mesher: greedy + cache (same global options, so it lives in this test).
        let jobs = [greedy_mesh::MeshJob { pos: [0, 0, 0], section: &s, neighbors: Neighbors::default(), light: None, version: Some(1), lod: 0 }];
        config::set(config::GREEDY_MESHING, true);
        config::set(config::MESH_CACHING, true);
        let first = engine::build_meshes(&jobs, &p);
        assert_eq!(first[0].vertex_count(), 24);
        assert!(engine::cache_len() >= 1);
        let again = engine::build_meshes(&jobs, &p);
        assert!(std::sync::Arc::ptr_eq(&first[0], &again[0]), "static chunk comes from the cache");
        let bumped = [greedy_mesh::MeshJob { pos: [0, 0, 0], section: &s, neighbors: Neighbors::default(), light: None, version: Some(2), lod: 0 }];
        assert!(!std::sync::Arc::ptr_eq(&first[0], &engine::build_meshes(&bumped, &p)[0]));
        assert_eq!(engine::on_block_changed([3, 3, 3]), 1);
        config::set(config::GREEDY_MESHING, false);
        let plain = engine::build_meshes(&jobs, &p);
        assert_eq!(plain[0].vertex_count(), 6 * 256 * 4);
        assert_eq!(mode_name(), "Face culling");
        config::set(config::MESH_CACHING, false);
        let uncached = engine::build_meshes(&jobs, &p);
        assert_eq!(uncached[0], plain[0]);
        assert_eq!(engine::cache_len(), 0);
        config::set(config::GREEDY_MESHING, true);
        config::set(config::MESH_CACHING, true);
        assert_eq!(mode_name(), "Greedy meshing");

        // Settings buttons flip and report what to store.
        assert_eq!(flip(config::HUD), Some(("hud", false)));
        assert!(settings_buttons()[config::HUD].ends_with("OFF"));
        assert_eq!(flip(config::HUD), Some(("hud", true)));
        assert_eq!(flip(99), None);
        assert_eq!(config::stored(false), "false");

        // v3: smooth lighting + LOD through the facade (same global options, so it lives here).
        config::set(config::SMOOTH_LIGHTING, true);
        config::set(config::DISTANCE_LOD, true);
        config::set(config::DRAW_BATCHING, true);
        config::set_lod_distance(8);
        assert_eq!(engine::lod_level([0, 0, 0], [0, 0, 0]), 0);
        assert_eq!(engine::lod_level([10, 0, 0], [0, 0, 0]), 1);
        let far = [greedy_mesh::MeshJob { pos: [0, 0, 0], section: &s, neighbors: Neighbors::default(), light: None, version: Some(9), lod: 2 }];
        let coarse = engine::build_meshes(&far, &p);
        assert_eq!(coarse[0].vertex_count(), 24);
        config::set(config::DISTANCE_LOD, false);
        assert_eq!(engine::lod_level([10, 0, 0], [0, 0, 0]), 0);
        let near = engine::build_meshes(&far, &p);
        assert!(!std::sync::Arc::ptr_eq(&coarse[0], &near[0]), "LOD level is part of the cache key");
        config::set(config::DISTANCE_LOD, true);
        let plan = engine::plan_draws([0.0; 3], &[([0, 0, 0], std::sync::Arc::clone(&near[0])), ([1, 0, 0], std::sync::Arc::clone(&near[0]))], &p);
        assert_eq!(plan.draw_calls, 1);
        assert_eq!(plan.draw_calls_unbatched, 2);
        assert_eq!(flip_any(config::TOGGLES.len()).map(|(k, _)| k), Some("lod_distance"));
        assert_eq!(flip_any(config::DRAW_BATCHING), Some(("draw_batching", "false")));
        assert_eq!(flip_any(config::DRAW_BATCHING), Some(("draw_batching", "true")));
        assert_eq!(flip_any(99), None);
        on_frame(Duration::from_millis(8), |_| None);
        let lines = hud_lines(60.0);
        assert!(lines.iter().any(|l| l.starts_with("Polygons saved:")), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Draw calls:")), "{lines:?}");
    }
}
