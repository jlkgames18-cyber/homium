// Horizon Rust Optimizer: a Sodium-style rendering helper for Horizon (Minecraft in Rust).
//
// This one file is BOTH the standalone Cargo library (`cargo test` runs the tests at the bottom
// without the game) and the module horizon-mixins injects as `crate::game::horizon_rust_optimizer`.
// horizon-mixins rules: only plain `//` comments here (no `//!`, no `#![..]`), no `mod x;` files.
//
// Layout:
//   section   16x16x16 chunk sections, faces, neighbours, block opacity table
//   face_cull parallel hidden-face / occlusion culling (rayon)
//   frustum   fast AABB-vs-frustum culling (glam)
//   config    the ON/OFF options shown in Options > Mods
//   stats     per-frame counters shown on the HUD
//   engine    the facade the mixin hooks and the mesher call (dedicated rayon pool, honours the options)

use glam::{Mat4, Vec3, Vec4};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Duration;

pub const ID: &str = "horizon_rust_optimizer";
pub const NAME: &str = "Horizon Rust Optimizer";
pub const VERSION: &str = "1.0.0";
pub const DESCRIPTION: &str =
    "Parallel hidden-face culling and fast frustum culling for chunk rendering.";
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
            let near = match depth {
                DepthRange::ZeroToOne => r2,
                DepthRange::MinusOneToOne => r3 + r2,
            };
            let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, near, r3 - r2];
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
    use super::{AtomicU8, Ordering};

    pub const FACE_CULLING: usize = 0;
    pub const FRUSTUM_CULLING: usize = 1;
    pub const PARALLEL: usize = 2;
    pub const HUD: usize = 3;

    // (key kept in the settings file, label on the button). The index is the option's number.
    pub const TOGGLES: &[(&str, &str)] = &[
        ("face_culling", "Hidden face culling"),
        ("frustum_culling", "Frustum culling"),
        ("parallel", "Parallel processing"),
        ("hud", "Statistics HUD"),
    ];

    const ALL: u8 = (1u8 << TOGGLES.len()) - 1;

    // Everything is ON until the settings files say otherwise.
    static FLAGS: AtomicU8 = AtomicU8::new(ALL);
    static LOADED: AtomicU8 = AtomicU8::new(0);

    #[inline]
    pub fn enabled(option: usize) -> bool {
        FLAGS.load(Ordering::Relaxed) & (1 << option) != 0
    }

    pub fn set(option: usize, on: bool) {
        let bit = 1u8 << option;
        if on {
            FLAGS.fetch_or(bit, Ordering::Relaxed);
        } else {
            FLAGS.fetch_and(!bit, Ordering::Relaxed);
        }
        LOADED.fetch_or(bit, Ordering::Relaxed);
    }

    // Reads every option once from the game's settings (`native_setting`); later calls are free.
    pub fn sync(read: impl Fn(&str) -> Option<String>) {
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
    static ACC: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static LAST: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
    static FRAME_EMA_US: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Snapshot {
        pub sections_tested: u64,
        pub sections_culled: u64,
        pub faces_possible: u64,
        pub faces_hidden: u64,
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
            frame_ms: FRAME_EMA_US.load(Ordering::Relaxed) as f32 / 1000.0,
        }
    }

    pub fn percent(part: u64, whole: u64) -> f32 {
        if whole == 0 { 0.0 } else { part as f32 * 100.0 / whole as f32 }
    }
}

// ---------------------------------------------------------------------------------------------
// Engine facade: what the mesher and the camera code call
// ---------------------------------------------------------------------------------------------
pub mod engine {
    use super::config;
    use super::face_cull::{self, FaceMask, SectionJob};
    use super::frustum::{self, CullParams, Frustum};
    use super::section::BlockProps;
    use super::stats;
    use std::sync::OnceLock;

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

    // Hidden-face culling for a batch of sections; honours the options and feeds the HUD counters.
    pub fn cull_faces(jobs: &[SectionJob<'_>], props: &BlockProps) -> Vec<FaceMask> {
        let masks: Vec<FaceMask> = if !config::enabled(config::FACE_CULLING) {
            jobs.iter().map(|job| FaceMask::all_visible(job.section)).collect()
        } else if config::enabled(config::PARALLEL) {
            run(|| face_cull::cull_sections(jobs, props))
        } else {
            jobs.iter()
                .map(|job| face_cull::compute_mask(job.section, &job.neighbors, props, face_cull::Execution::Sequential))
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

pub fn settings_buttons() -> Vec<String> {
    (0..config::TOGGLES.len()).map(config::label).collect()
}

// A click on settings button `button`: flips the option; returns the (key, new value) to keep.
pub fn flip(button: usize) -> Option<(&'static str, bool)> {
    let (key, _) = *config::TOGGLES.get(button)?;
    let on = !config::enabled(button);
    config::set(button, on);
    Some((key, on))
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
    ]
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

        // Settings buttons flip and report what to store.
        assert_eq!(flip(config::HUD), Some(("hud", false)));
        assert!(settings_buttons()[config::HUD].ends_with("OFF"));
        assert_eq!(flip(config::HUD), Some(("hud", true)));
        assert_eq!(flip(99), None);
        assert_eq!(config::stored(false), "false");
    }
}
