// Horizon Rust Optimizer: a Sodium-style rendering helper for Horizon (Minecraft in Rust).
//
// This one file is BOTH the standalone Cargo library (`cargo test` runs the tests at the bottom
// without the game) and the module horizon-mixins injects as `crate::game::horizon_rust_optimizer`.
// horizon-mixins rules: only plain `//` comments here (no `//!`, no `#![..]`), no `mod x;` files.
//
// Layout:
//   section   16x16x16 chunk sections, faces, neighbours, block opacity table
//   par       v5.1: tiny std-only data-parallel helpers (replaces rayon, which Horizon does not depend on)
//   face_cull parallel hidden-face / occlusion culling
//   frustum   fast AABB-vs-frustum culling (glam; ZeroToOne, MinusOneToOne and ReversedZ depth)
//   greedy_mesh  parallel greedy meshing: coplanar faces of one block + light become one quad;
//                v3 smooth lighting: per-corner light + vertex AO (faces shaded alike still merge)
//   vertex_pack  one u64 per vertex (bit-packed, incl. 2-bit AO) + 16-bit indices + camera-relative offsets
//   mesh_cache   position + version + mode -> finished mesh, LRU, invalidated on block edits
//   lod_mesher   v3: far sections meshed on a coarser grid (2x2x2 / 4x4x4 / 8x8x8 blocks per cell)
//   draw_batcher v3: Opaque / Translucent split + one multi-draw indirect batch per material
//   config    the ON/OFF options shown in Options > Mods
//   presets   v5: Quality / Balanced / Performance / Vanilla in one click or key
//   adaptive  v5: moves the LOD distance to keep the target frame rate
//   frame_log v5: average / 1 % low / worst frame time of the last 240 frames
//   stats     per-frame counters shown on the HUD
//   special_blocks v4: fluids (levels, smooth corners), cross plants, slabs, stairs, fences: own mesh, never greedy-merged,
//                never hide the faces of solid blocks, same smooth light
//   gpu_arena v4: sub-allocation of mesh data inside a few big vertex / index pages (no per-frame buffer churn)
//   guard     v5.2: circuit breaker (slow frames / panics switch the pipeline off instead of freezing or crashing the game)
//   pipeline  v4: what the mixin hooks call: tables, mesher / block / render hooks, resident meshes, per-frame draw plan
//   engine    the facade the mixin hooks and the mesher call (parallel through `par`, honours the options)

use glam::{Mat4, Vec3, Vec4};
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8, Ordering};
use std::time::Duration;

pub const ID: &str = "horizon_rust_optimizer";
pub const NAME: &str = "Horizon Rust Optimizer";
pub const VERSION: &str = "6.0.0";
pub const DESCRIPTION: &str =
    "Parallel face culling, greedy meshing, smooth lighting + AO, distance LOD (automatic, adaptive to your FPS target), draw batching, mesh caching, packed vertices, frustum culling, fluid / non-cubic block meshes, a GPU arena allocator, quality presets and frame time statistics.";
pub const AUTHOR: &str = "Horizon Rust Optimizer contributors";

// The mod's keys, as Options > Mods lists them: name, label, default key.
pub const KEYS: &[[&str; 3]] = &[
    ["toggle_hud", "Toggle optimizer HUD", "key.keyboard.f8"],
    ["cycle_preset", "Next optimizer preset", "key.keyboard.f9"],
];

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
// Data parallelism (std only)
//
// v5.1: the optimizer used rayon, but this file is injected into Horizon's `horizon-client-render` crate, which
// does not depend on rayon, and horizon-mixins cannot add registry packages that Horizon's Cargo.lock does not
// already contain. These helpers only need `std`: tasks are handed out through an atomic counter (so uneven tasks
// balance themselves), results always come back in input order, and the calling thread works too.
// ---------------------------------------------------------------------------------------------
pub mod par {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::OnceLock;

    // Threads that take part in one parallel call (the caller included). One core is left to the game itself.
    pub fn threads() -> usize {
        static THREADS: OnceLock<usize> = OnceLock::new();
        *THREADS.get_or_init(|| {
            let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
            cores.saturating_sub(1).max(1)
        })
    }

    // v6.0: helper threads are a GLOBAL budget. v5.x spawned `cores - 1` fresh OS threads for every parallel call,
    // and the game's mesher workers call this for every section at the same time: hundreds of thread creations per
    // second (expensive on Windows) and many times more runnable threads than cores, which starved the render
    // thread (single-digit FPS). Now all callers together never run more than `threads() - 1` helpers; a caller that
    // gets none simply does the work itself (the shared counters keep the result identical).
    static HELPERS_IN_USE: AtomicUsize = AtomicUsize::new(0);

    // Below this many tasks a thread start costs more than it saves.
    const MIN_TASKS_FOR_HELPERS: usize = 4;

    struct Lease(usize);

    impl Lease {
        // Reserves up to `want` helper threads from what is left of the budget (possibly none).
        fn take(want: usize) -> Lease {
            let budget = threads().saturating_sub(1);
            let mut used = HELPERS_IN_USE.load(Ordering::Relaxed);
            loop {
                let grant = want.min(budget.saturating_sub(used));
                if grant == 0 {
                    return Lease(0);
                }
                match HELPERS_IN_USE.compare_exchange_weak(used, used + grant, Ordering::AcqRel, Ordering::Relaxed) {
                    Ok(_) => return Lease(grant),
                    Err(now) => used = now,
                }
            }
        }
    }

    impl Drop for Lease {
        fn drop(&mut self) {
            if self.0 > 0 {
                HELPERS_IN_USE.fetch_sub(self.0, Ordering::AcqRel);
            }
        }
    }

    // How many threads (the caller included) one call with `tasks` tasks may use right now.
    fn lease_for(tasks: usize) -> Lease {
        if tasks < MIN_TASKS_FOR_HELPERS {
            return Lease(0);
        }
        Lease::take(threads().min(tasks).saturating_sub(1))
    }

    // Runs `worker` on the caller and on `helpers` extra threads. A thread that cannot be spawned is simply
    // missing: the others pull its share from the shared counter.
    fn fan_out<W: Fn() + Sync>(helpers: usize, worker: W) {
        if helpers == 0 {
            worker();
            return;
        }
        std::thread::scope(|scope| {
            for i in 1..=helpers {
                let _ = std::thread::Builder::new().name(format!("hro-worker-{i}")).spawn_scoped(scope, &worker);
            }
            worker();
        });
    }

    // `f(0), f(1), ... f(n - 1)` in index order; `grain` consecutive indices form one task (use 1 for heavy items).
    pub fn map_range<R: Send>(n: usize, grain: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
        let grain = grain.max(1);
        let tasks = n.div_ceil(grain);
        let lease = lease_for(tasks);
        if lease.0 == 0 {
            return (0..n).map(f).collect();
        }
        let next = AtomicUsize::new(0);
        let done = std::sync::Mutex::new(Vec::<(usize, Vec<R>)>::with_capacity(tasks));
        fan_out(lease.0, || {
            let mut mine = Vec::new();
            loop {
                let task = next.fetch_add(1, Ordering::Relaxed);
                if task >= tasks {
                    break;
                }
                let range = task * grain..((task + 1) * grain).min(n);
                mine.push((task, range.map(&f).collect::<Vec<R>>()));
            }
            done.lock().unwrap_or_else(|p| p.into_inner()).extend(mine);
        });
        let mut parts = done.into_inner().unwrap_or_else(|p| p.into_inner());
        parts.sort_unstable_by_key(|(task, _)| *task);
        parts.into_iter().flat_map(|(_, part)| part).collect()
    }

    // `f(&item)` for every item, in order.
    pub fn map_slice<T: Sync, R: Send>(items: &[T], grain: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
        map_range(items.len(), grain, |i| f(&items[i]))
    }

    // `f(chunk_index, chunk)` for every `size`-element chunk of `data`, in order; the chunks are disjoint, so each
    // call may write its own chunk. Chunks are dealt out up front (use it for a few similar-sized chunks).
    pub fn map_chunks_mut<T: Send, R: Send>(data: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) -> R + Sync) -> Vec<R> {
        let chunks: Vec<(usize, &mut [T])> = data.chunks_mut(size.max(1)).enumerate().collect();
        let count = chunks.len();
        let lease = lease_for(count);
        let workers = lease.0 + 1;
        if workers <= 1 {
            return chunks.into_iter().map(|(i, chunk)| f(i, chunk)).collect();
        }
        let mut lanes: Vec<Vec<(usize, &mut [T])>> = (0..workers).map(|_| Vec::new()).collect();
        for (i, chunk) in chunks {
            lanes[i % workers].push((i, chunk));
        }
        let mut results: Vec<Option<R>> = (0..count).map(|_| None).collect();
        let f = &f;
        let finished: Vec<Vec<(usize, R)>> = std::thread::scope(|scope| {
            let mut lanes = lanes.into_iter();
            let own = lanes.next().unwrap_or_default();
            let handles: Vec<_> = lanes
                .map(|lane| scope.spawn(move || lane.into_iter().map(|(i, chunk)| (i, f(i, chunk))).collect::<Vec<_>>()))
                .collect();
            let mut all = vec![own.into_iter().map(|(i, chunk)| (i, f(i, chunk))).collect::<Vec<_>>()];
            for handle in handles {
                match handle.join() {
                    Ok(part) => all.push(part),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
            all
        });
        for (i, r) in finished.into_iter().flatten() {
            results[i] = Some(r);
        }
        results.into_iter().flatten().collect()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn map_range_keeps_the_order_for_every_grain() {
            for n in [0usize, 1, 2, 7, 100, 1000] {
                for grain in [1usize, 3, 256, 5000] {
                    let got = map_range(n, grain, |i| i * 2);
                    let want: Vec<usize> = (0..n).map(|i| i * 2).collect();
                    assert_eq!(got, want, "n={n} grain={grain}");
                }
            }
        }

        #[test]
        fn helper_threads_stay_inside_the_global_budget() {
            let budget = threads().saturating_sub(1);
            let a = Lease::take(usize::MAX);
            let b = Lease::take(usize::MAX);
            assert!(a.0 <= budget && a.0 + b.0 <= budget, "a={} b={} budget={budget}", a.0, b.0);
            drop((a, b));
            // Everything is handed back: a nested / repeated call can lease again.
            let c = Lease::take(usize::MAX);
            assert_eq!(c.0, budget);
        }

        #[test]
        fn small_jobs_never_start_threads() {
            assert_eq!(lease_for(1).0, 0);
            assert_eq!(lease_for(MIN_TASKS_FOR_HELPERS - 1).0, 0);
        }

        #[test]
        fn map_slice_matches_the_sequential_map() {
            let data: Vec<u32> = (0..513).collect();
            assert_eq!(map_slice(&data, 4, |&v| v + 1), data.iter().map(|&v| v + 1).collect::<Vec<_>>());
        }

        #[test]
        fn map_chunks_mut_writes_disjoint_chunks_in_order() {
            let mut data = vec![0u32; 64];
            let sums = map_chunks_mut(&mut data, 16, |i, chunk| {
                chunk.iter_mut().for_each(|v| *v = i as u32 + 1);
                chunk.len()
            });
            assert_eq!(sums, vec![16; 4]);
            assert!(data.chunks(16).enumerate().all(|(i, c)| c.iter().all(|&v| v == i as u32 + 1)));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Parallel hidden-face / occlusion culling
// ---------------------------------------------------------------------------------------------
pub mod face_cull {
    use super::par;
    use super::section::{index, BlockId, BlockProps, Face, Neighbors, Section, AIR, AREA, SIZE, VOLUME};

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
            Execution::Parallel => par::map_chunks_mut(&mut mask.bits, AREA, |y, layer| mask_layer(section, nb, props, y, layer))
                .into_iter()
                .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1)),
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

    // Many sections at once: one task per section (the best split when a whole view is remeshed).
    pub fn cull_sections(jobs: &[SectionJob<'_>], props: &BlockProps) -> Vec<FaceMask> {
        par::map_slice(jobs, 1, |job| compute_mask(job.section, &job.neighbors, props, Execution::Sequential))
    }
}

// ---------------------------------------------------------------------------------------------
// Frustum culling
// ---------------------------------------------------------------------------------------------
pub mod frustum {
    use super::{par, Mat4, Vec3, Vec4};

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
            par::map_slice(positions, 256, |&pos| section_visible(frustum, pos, params))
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
    pub const SPECIAL_BLOCKS: usize = 9;
    // v5: lowers the LOD distance by itself when the frame rate drops below the target.
    pub const ADAPTIVE_LOD: usize = 10;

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
        ("special_blocks", "Special block optimization"),
        ("adaptive_lod", "Adaptive LOD"),
    ];

    // Every option is ON until the settings files say otherwise, except these (they change behaviour by themselves).
    const DEFAULT_OFF: u16 = 1 << ADAPTIVE_LOD;

    // The LOD distance is a number, not an ON/OFF option: the button after the toggles cycles through
    // these (in sections / chunks). Sections closer than this are drawn at full detail.
    pub const LOD_KEY: &str = "lod_distance";
    pub const LOD_CHOICES: [(u8, &str); 7] =
        [(4, "4"), (6, "6"), (8, "8"), (12, "12"), (16, "16"), (24, "24"), (32, "32")];
    static LOD_DISTANCE: AtomicU8 = AtomicU8::new(12);
    static LOD_LOADED: AtomicU8 = AtomicU8::new(0);
    // v5: the distance the adaptive controller settled on (0 = not used yet). Never above the player's distance.
    static LOD_ADAPTIVE: AtomicU8 = AtomicU8::new(0);

    // v5: the frame rate the adaptive LOD tries to keep (the button after the LOD distance cycles through these).
    pub const FPS_KEY: &str = "target_fps";
    pub const FPS_CHOICES: [(u16, &str); 7] =
        [(30, "30"), (45, "45"), (60, "60"), (75, "75"), (90, "90"), (120, "120"), (144, "144")];
    static TARGET_FPS: AtomicU16 = AtomicU16::new(60);
    static FPS_LOADED: AtomicU8 = AtomicU8::new(0);

    // The distance the player chose (what the settings file keeps).
    pub fn base_lod_distance() -> u8 {
        LOD_DISTANCE.load(Ordering::Relaxed)
    }

    // The distance in use: the player's, or the adaptive one (never larger) while Adaptive LOD is ON.
    pub fn lod_distance() -> u8 {
        let base = base_lod_distance();
        if enabled(ADAPTIVE_LOD) {
            let adaptive = LOD_ADAPTIVE.load(Ordering::Relaxed);
            if adaptive != 0 {
                return adaptive.min(base);
            }
        }
        base
    }

    pub fn set_lod_distance(value: u8) {
        LOD_DISTANCE.store(value.clamp(2, 64), Ordering::Relaxed);
        LOD_ADAPTIVE.store(0, Ordering::Relaxed);
        LOD_LOADED.store(1, Ordering::Relaxed);
    }

    // Used by the adaptive controller only.
    pub fn set_adaptive_lod_distance(value: u8) {
        LOD_ADAPTIVE.store(value.clamp(2, base_lod_distance().max(2)), Ordering::Relaxed);
    }

    pub fn reset_adaptive_lod() {
        LOD_ADAPTIVE.store(0, Ordering::Relaxed);
    }

    // Next choice above the current one (wraps around); returns the text to keep in the settings file.
    pub fn cycle_lod_distance() -> &'static str {
        let current = base_lod_distance();
        let (next, text) = LOD_CHOICES.iter().copied().find(|&(v, _)| v > current).unwrap_or(LOD_CHOICES[0]);
        set_lod_distance(next);
        text
    }

    pub fn lod_label() -> String {
        let (base, now) = (base_lod_distance(), lod_distance());
        if now != base {
            format!("LOD distance: {base} chunks (now {now})")
        } else {
            format!("LOD distance: {base} chunks")
        }
    }

    pub fn target_fps() -> u16 {
        TARGET_FPS.load(Ordering::Relaxed)
    }

    pub fn set_target_fps(value: u16) {
        TARGET_FPS.store(value.clamp(10, 1000), Ordering::Relaxed);
        FPS_LOADED.store(1, Ordering::Relaxed);
    }

    pub fn cycle_target_fps() -> &'static str {
        let current = target_fps();
        let (next, text) = FPS_CHOICES.iter().copied().find(|&(v, _)| v > current).unwrap_or(FPS_CHOICES[0]);
        set_target_fps(next);
        text
    }

    pub fn fps_label() -> String {
        format!("Target FPS (Adaptive LOD): {}", target_fps())
    }

    const ALL: u16 = (1u16 << TOGGLES.len()) - 1;
    const _: () = assert!(TOGGLES.len() <= 16, "the options are kept in one u16");

    // Every option is ON (except DEFAULT_OFF) until the settings files say otherwise.
    static FLAGS: AtomicU16 = AtomicU16::new(ALL & !DEFAULT_OFF);
    static LOADED: AtomicU16 = AtomicU16::new(0);

    #[inline]
    pub fn enabled(option: usize) -> bool {
        FLAGS.load(Ordering::Relaxed) & (1 << option) != 0
    }

    // The ON/OFF bits of all options (bit n = option n).
    pub fn flags() -> u16 {
        FLAGS.load(Ordering::Relaxed)
    }

    pub fn set(option: usize, on: bool) {
        let bit = 1u16 << option;
        if on {
            FLAGS.fetch_or(bit, Ordering::Relaxed);
        } else {
            FLAGS.fetch_and(!bit, Ordering::Relaxed);
        }
        if option == ADAPTIVE_LOD {
            reset_adaptive_lod();
        }
        LOADED.fetch_or(bit, Ordering::Relaxed);
    }

    // "true" / "1" / "on" / "yes" and "false" / "0" / "off" / "no" in any case; anything else is not a value.
    pub fn parse_bool(text: &str) -> Option<bool> {
        match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "on" | "yes" => Some(true),
            "false" | "0" | "off" | "no" => Some(false),
            _ => None,
        }
    }

    // Reads every option once from the game's settings (`native_setting`); later calls are free.
    pub fn sync(read: impl Fn(&str) -> Option<String>) {
        if LOD_LOADED.load(Ordering::Relaxed) == 0 {
            if let Some(v) = read(LOD_KEY).and_then(|v| v.trim().parse::<u8>().ok()) {
                set_lod_distance(v);
            }
            LOD_LOADED.store(1, Ordering::Relaxed);
        }
        if FPS_LOADED.load(Ordering::Relaxed) == 0 {
            if let Some(v) = read(FPS_KEY).and_then(|v| v.trim().parse::<u16>().ok()) {
                set_target_fps(v);
            }
            FPS_LOADED.store(1, Ordering::Relaxed);
        }
        let loaded = LOADED.load(Ordering::Relaxed);
        if loaded == ALL {
            return;
        }
        for (i, (key, _)) in TOGGLES.iter().enumerate() {
            if loaded & (1 << i) == 0 {
                let default = DEFAULT_OFF & (1 << i) == 0;
                set(i, read(key).and_then(|v| parse_bool(&v)).unwrap_or(default));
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
// v5: presets (one button / key sets every option and the LOD distance at once)
// ---------------------------------------------------------------------------------------------
pub mod presets {
    use super::config;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Preset {
        pub name: &'static str,
        // Bit n set = option n is OFF in this preset (the HUD option is never touched by a preset).
        pub off: u16,
        pub lod: u8,
        // Some: also sets the Adaptive LOD target.
        pub target_fps: Option<u16>,
    }

    const fn bit(option: usize) -> u16 {
        1 << option
    }

    // Everything but the HUD toggle.
    pub const MASK: u16 = ((1u16 << config::TOGGLES.len()) - 1) & !bit(config::HUD);

    pub const PRESETS: [Preset; 4] = [
        // Far sight lines, full detail, nothing automatic.
        Preset { name: "Quality", off: bit(config::ADAPTIVE_LOD), lod: 24, target_fps: None },
        // The defaults.
        Preset { name: "Balanced", off: bit(config::ADAPTIVE_LOD), lod: 12, target_fps: None },
        // Cheaper light, close LOD, and the controller keeps 60 FPS.
        Preset { name: "Performance", off: bit(config::SMOOTH_LIGHTING), lod: 6, target_fps: Some(60) },
        // Every optimization OFF: to compare with the game without the mod.
        Preset { name: "Vanilla", off: MASK, lod: 12, target_fps: None },
    ];

    // The preset the current options match, if any.
    pub fn current() -> Option<usize> {
        let on = config::flags() & MASK;
        PRESETS.iter().position(|p| on == MASK & !p.off && config::base_lod_distance() == p.lod)
    }

    pub fn current_name() -> &'static str {
        current().map_or("Custom", |i| PRESETS[i].name)
    }

    pub fn label() -> String {
        format!("Preset: {}", current_name())
    }

    // Applies preset `index`; returns every (key, value) the game must keep in its settings.
    pub fn apply(index: usize) -> Vec<(&'static str, &'static str)> {
        let Some(preset) = PRESETS.get(index) else {
            return Vec::new();
        };
        let mut changes = Vec::new();
        for (option, (key, _)) in config::TOGGLES.iter().enumerate() {
            if MASK & bit(option) == 0 {
                continue;
            }
            let on = preset.off & bit(option) == 0;
            config::set(option, on);
            changes.push((*key, config::stored(on)));
        }
        config::set_lod_distance(preset.lod);
        if let Some((_, text)) = config::LOD_CHOICES.iter().find(|(v, _)| *v == preset.lod) {
            changes.push((config::LOD_KEY, *text));
        }
        if let Some(fps) = preset.target_fps {
            config::set_target_fps(fps);
            if let Some((_, text)) = config::FPS_CHOICES.iter().find(|(v, _)| *v == fps) {
                changes.push((config::FPS_KEY, *text));
            }
        }
        changes
    }

    // Next preset after the current one (Custom -> the first).
    pub fn cycle() -> Vec<(&'static str, &'static str)> {
        apply(current().map_or(0, |i| (i + 1) % PRESETS.len()))
    }
}

// ---------------------------------------------------------------------------------------------
// v5: adaptive LOD (keeps the frame rate near the target by moving the LOD distance)
// ---------------------------------------------------------------------------------------------
pub mod adaptive {
    use super::config;
    use std::sync::Mutex;

    // Frames between two looks at the frame time.
    pub const INTERVAL: u32 = 90;
    // Looks to skip after a change (the new distance needs time to show in the frame time).
    pub const COOLDOWN: u32 = 3;
    // Lower the distance when frames take 10 % more than the target, raise it when they take 30 % less.
    const SLOW: f32 = 1.10;
    const FAST: f32 = 0.70;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Decision {
        Keep,
        Lower(u8),
        Raise(u8),
    }

    // The pure rule. `current` is the distance in use, `cap` the player's own distance (never exceeded).
    pub fn decide(frame_ms: f32, target_fps: u16, current: u8, cap: u8) -> Decision {
        if !frame_ms.is_finite() || frame_ms <= 0.0 || target_fps == 0 {
            return Decision::Keep;
        }
        let target_ms = 1000.0 / target_fps as f32;
        if frame_ms > target_ms * SLOW {
            let lower = config::LOD_CHOICES.iter().rev().map(|&(v, _)| v).find(|&v| v < current);
            return lower.map_or(Decision::Keep, Decision::Lower);
        }
        if frame_ms < target_ms * FAST && current < cap {
            let raise = config::LOD_CHOICES.iter().map(|&(v, _)| v).find(|&v| v > current).map(|v| v.min(cap));
            return raise.filter(|&v| v > current).map_or(Decision::Keep, Decision::Raise);
        }
        Decision::Keep
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct Controller {
        frames: u32,
        cooldown: u32,
    }

    impl Controller {
        pub const fn new() -> Self {
            Self { frames: 0, cooldown: 0 }
        }

        // One call per frame; decides once every INTERVAL frames.
        pub fn tick(&mut self, frame_ms: f32, target_fps: u16, current: u8, cap: u8) -> Decision {
            self.frames += 1;
            if self.frames < INTERVAL {
                return Decision::Keep;
            }
            self.frames = 0;
            if self.cooldown > 0 {
                self.cooldown -= 1;
                return Decision::Keep;
            }
            let decision = decide(frame_ms, target_fps, current, cap);
            if decision != Decision::Keep {
                self.cooldown = COOLDOWN;
            }
            decision
        }

        pub fn reset(&mut self) {
            *self = Self::new();
        }
    }

    static CONTROLLER: Mutex<Controller> = Mutex::new(Controller::new());

    // Called once per frame with the smoothed frame time; moves the distance while the option is ON.
    pub fn on_frame(frame_ms: f32) -> Decision {
        let mut controller = CONTROLLER.lock().unwrap_or_else(|p| p.into_inner());
        if !config::enabled(config::ADAPTIVE_LOD) {
            controller.reset();
            return Decision::Keep;
        }
        let decision = controller.tick(frame_ms, config::target_fps(), config::lod_distance(), config::base_lod_distance());
        match decision {
            Decision::Lower(v) | Decision::Raise(v) => config::set_adaptive_lod_distance(v),
            Decision::Keep => {}
        }
        decision
    }
}

// ---------------------------------------------------------------------------------------------
// v5: frame time history (average, 1 % low, worst frame of the last 240 frames)
// ---------------------------------------------------------------------------------------------
pub mod frame_log {
    use std::sync::Mutex;

    pub const CAPACITY: usize = 240;

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Summary {
        pub samples: usize,
        pub avg_ms: f32,
        // 99th percentile frame time: the "1 % low" frame rate is 1000 / p99_ms.
        pub p99_ms: f32,
        pub max_ms: f32,
    }

    impl Summary {
        pub fn avg_fps(&self) -> f32 {
            if self.avg_ms > 0.0 { 1000.0 / self.avg_ms } else { 0.0 }
        }

        pub fn low_fps(&self) -> f32 {
            if self.p99_ms > 0.0 { 1000.0 / self.p99_ms } else { 0.0 }
        }
    }

    pub struct FrameLog {
        buf: [f32; CAPACITY],
        len: usize,
        head: usize,
    }

    impl FrameLog {
        pub const fn new() -> Self {
            Self { buf: [0.0; CAPACITY], len: 0, head: 0 }
        }

        // Ignores NaN / zero / negative times; one hitch (a loading screen) counts at most 5 s.
        pub fn push(&mut self, ms: f32) {
            if !ms.is_finite() || ms <= 0.0 {
                return;
            }
            self.buf[self.head] = ms.min(5000.0);
            self.head = (self.head + 1) % CAPACITY;
            self.len = (self.len + 1).min(CAPACITY);
        }

        pub fn clear(&mut self) {
            *self = Self::new();
        }

        pub fn summary(&self) -> Summary {
            if self.len == 0 {
                return Summary::default();
            }
            let mut sorted = self.buf[..self.len].to_vec();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let n = sorted.len();
            let rank = ((n as f32 * 0.99).ceil() as usize).clamp(1, n);
            Summary {
                samples: n,
                avg_ms: sorted.iter().sum::<f32>() / n as f32,
                p99_ms: sorted[rank - 1],
                max_ms: sorted[n - 1],
            }
        }
    }

    impl Default for FrameLog {
        fn default() -> Self {
            Self::new()
        }
    }

    static LOG: Mutex<FrameLog> = Mutex::new(FrameLog::new());

    pub fn record(ms: f32) {
        LOG.lock().unwrap_or_else(|p| p.into_inner()).push(ms);
    }

    pub fn summary() -> Summary {
        LOG.lock().unwrap_or_else(|p| p.into_inner()).summary()
    }

    pub fn clear() {
        LOG.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
}

// ---------------------------------------------------------------------------------------------
// Counters for the HUD
// ---------------------------------------------------------------------------------------------
pub mod stats {
    use super::{AtomicU64, Duration, Ordering};

    // Collected during a frame, moved to LAST_* by `roll` at the frame's end.
    // 0 sections tested, 1 culled, 2 faces possible, 3 hidden, 4 faces before merging, 5 quads after, 6 cache hits, 7 misses,
    // 8 triangles vanilla would draw, 9 triangles drawn, 10 LOD sections, 11 draw calls unbatched, 12 draw calls issued,
    // 13 special-block quads (fluids, plants, stairs ...).
    #[allow(clippy::declare_interior_mutable_const)]
    const ZERO: AtomicU64 = AtomicU64::new(0);
    static ACC: [AtomicU64; 14] = [ZERO; 14];
    static LAST: [AtomicU64; 14] = [ZERO; 14];
    // v4 gauges (not per-frame counters): GPU arena bytes in use / reserved.
    static ARENA_USED: AtomicU64 = AtomicU64::new(0);
    static ARENA_CAPACITY: AtomicU64 = AtomicU64::new(0);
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
        pub special_quads: u64,
        pub arena_used: u64,
        pub arena_capacity: u64,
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

    pub fn record_special(quads: u64) {
        ACC[13].fetch_add(quads, Ordering::Relaxed);
    }

    // GPU arena usage (bytes in use, bytes reserved in pages).
    pub fn set_arena(used: u64, capacity: u64) {
        ARENA_USED.store(used, Ordering::Relaxed);
        ARENA_CAPACITY.store(capacity, Ordering::Relaxed);
    }

    // Smoothed frame time (exponential average, 1/16 weight).
    pub fn record_frame(elapsed: Duration) {
        let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
        let old = FRAME_EMA_US.load(Ordering::Relaxed);
        let new = if old == 0 { us } else { (old * 15 + us) / 16 };
        FRAME_EMA_US.store(new, Ordering::Relaxed);
        super::frame_log::record(us as f32 / 1000.0);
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
            special_quads: LAST[13].load(Ordering::Relaxed),
            arena_used: ARENA_USED.load(Ordering::Relaxed),
            arena_capacity: ARENA_CAPACITY.load(Ordering::Relaxed),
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
    use super::par;
    use super::section::{index, BlockId, BlockProps, Face, Neighbors, Section, AREA, SIZE, VOLUME};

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

    pub(super) fn light_at(light: &[u8], p: [i32; 3]) -> Option<u8> {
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
                if let Some(light) = super::average_light(sky, blk, cnt) {
                    shade.light[i] = light;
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
                let parts: Vec<Vec<Quad>> = par::map_range(tasks, 1, task);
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

    // Many sections at once: one task per section.
    pub fn mesh_sections(jobs: &[MeshJob<'_>], props: &BlockProps, cull: bool) -> Vec<GreedyMesh> {
        par::map_slice(jobs, 1, |job| mesh_section(job.section, &job.neighbors, props, job.light, cull, Execution::Sequential))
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
        // v4: fluids and non-cubic blocks (vertices in `special_blocks` layout: own shader / pipeline).
        pub special_opaque: MaterialBatch,
        pub special_translucent: MaterialBatch,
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
        special_opaque: Vec<Item<'a>>,
        special_translucent: Vec<Item<'a>>,
    }

    impl<'a> DrawBatcher<'a> {
        pub fn new(camera: [f64; 3]) -> Self {
            Self {
                camera,
                opaque: Vec::new(),
                translucent: Vec::new(),
                special_opaque: Vec::new(),
                special_translucent: Vec::new(),
            }
        }

        // v4: the special-block mesh of a section (own vertex layout, own batches).
        pub fn add_special(&mut self, pos: [i32; 3], mesh: &'a MaterialMesh) {
            let center = |a: usize| pos[a] as f64 * 16.0 + 8.0 - self.camera[a];
            let dist2 = center(0) * center(0) + center(1) * center(1) + center(2) * center(2);
            if !mesh.opaque.is_empty() {
                self.special_opaque.push(Item { pos, dist2, mesh: &mesh.opaque });
            }
            if !mesh.translucent.is_empty() {
                self.special_translucent.push(Item { pos, dist2, mesh: &mesh.translucent });
            }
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
            self.special_opaque.sort_by(|a, b| a.dist2.total_cmp(&b.dist2).then(a.pos.cmp(&b.pos)));
            self.special_translucent.sort_by(|a, b| b.dist2.total_cmp(&a.dist2).then(a.pos.cmp(&b.pos)));
            let opaque = assemble(self.camera, &self.opaque);
            let translucent = assemble(self.camera, &self.translucent);
            let special_opaque = assemble(self.camera, &self.special_opaque);
            let special_translucent = assemble(self.camera, &self.special_translucent);
            let all = [&opaque, &translucent, &special_opaque, &special_translucent];
            let unbatched: u32 = all.iter().map(|b| b.commands.len() as u32).sum();
            let calls: u32 = if batched { all.iter().map(|b| (!b.is_empty()) as u32).sum() } else { unbatched };
            BatchPlan {
                opaque,
                translucent,
                special_opaque,
                special_translucent,
                batched,
                draw_calls_unbatched: unbatched,
                draw_calls: calls,
            }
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
    use super::par;
    use super::section::{BlockProps, Section};
    use super::special_blocks::{self, SpecialRegistry};
    use super::stats;
    use super::vertex_pack::{self, PackedMesh};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    // Sections kept in the mesh cache.
    const CACHE_CAPACITY: usize = 2048;

    // Runs `work` on the calling thread: the parallel helpers (`par`) fan out by themselves. (This used to hand the
    // work to a private rayon pool; the call sites stay, so the intent "this is the parallel part" stays visible.)
    fn run<R>(work: impl FnOnce() -> R) -> R {
        work()
    }

    fn lock_cache() -> MutexGuard<'static, MeshCache> {
        static CACHE: OnceLock<Mutex<MeshCache>> = OnceLock::new();
        CACHE
            .get_or_init(|| Mutex::new(MeshCache::new(CACHE_CAPACITY)))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    // v4: finished special-block meshes per section position (one entry each, replaced on change).
    struct SpecialEntry {
        version: u64,
        mode: u8,
        mesh: Arc<MaterialMesh>,
    }

    const SPECIAL_CAPACITY: usize = 1024;

    fn lock_special() -> MutexGuard<'static, HashMap<[i32; 3], SpecialEntry>> {
        static CACHE: OnceLock<Mutex<HashMap<[i32; 3], SpecialEntry>>> = OnceLock::new();
        CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    // The section and everything around it (fluid corner heights read the diagonal sections too).
    fn forget_special_around(pos: [i32; 3]) {
        let mut cache = lock_special();
        if cache.is_empty() {
            return;
        }
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    cache.remove(&[pos[0] + dx, pos[1] + dy, pos[2] + dz]);
                }
            }
        }
    }

    pub fn cache_len() -> usize {
        lock_cache().len()
    }

    // Forget every cached mesh (resource pack reload, block property changes ...).
    pub fn clear_mesh_cache() {
        lock_cache().clear();
        lock_special().clear();
    }

    // A section changed: rebuild it and its six neighbours. Returns how many meshes were dropped.
    pub fn invalidate_section(pos: [i32; 3]) -> usize {
        forget_special_around(pos);
        lock_cache().invalidate_around(pos)
    }

    // A block was broken or placed at these world coordinates.
    pub fn on_block_changed(block: [i32; 3]) -> usize {
        forget_special_around(block.map(|v| v >> 4));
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

    fn mesh_one(
        job: &MeshJob<'_>,
        props: &BlockProps,
        greedy: bool,
        cull: bool,
        smooth: bool,
        exec: Execution,
        special: Option<&SpecialRegistry>,
    ) -> Built {
        // v4: fluids and non-cubic blocks are air for the cube meshers (they get their own mesh).
        let stripped = special.and_then(|registry| registry.strip(job.section));
        let section: &Section = stripped.as_ref().unwrap_or(job.section);
        let mask = if cull {
            face_cull::compute_mask(section, &job.neighbors, props, exec)
        } else {
            FaceMask::all_visible(section)
        };
        let lod = effective_lod(job);
        let mesh = if lod > 0 {
            // Far section: coarse grid, no AO. `source_faces` keeps the full-detail count for the HUD.
            let mut coarse = lod_mesher::mesh_section(section, &job.neighbors, props, job.light, lod);
            coarse.source_faces = mask.visible_faces;
            coarse
        } else {
            let ao = smooth.then_some(greedy_mesh::AoContext { nb: job.neighbors, props });
            if greedy {
                greedy_mesh::mesh_from_mask_ao(section, &mask, job.light, exec, ao)
            } else {
                GreedyMesh::from_faces_ao(&mask, section, job.light, ao)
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
        build_meshes_with(jobs, props, None)
    }

    // v4: like `build_meshes`; with a registry the special blocks are left out of the cube meshes
    // (use `build_all` to get their meshes too).
    pub fn build_meshes_with(
        jobs: &[MeshJob<'_>],
        props: &BlockProps,
        special: Option<&SpecialRegistry>,
    ) -> Vec<Arc<PackedMesh>> {
        let greedy = config::enabled(config::GREEDY_MESHING);
        let cull = config::enabled(config::FACE_CULLING);
        let parallel = config::enabled(config::PARALLEL);
        let caching = config::enabled(config::MESH_CACHING);
        let smooth = config::enabled(config::SMOOTH_LIGHTING);
        // Cache key part: everything that changes the mesh of a section (the LOD level is per section).
        let mode_of = |job: &MeshJob<'_>| -> u8 {
            (greedy as u8) | ((cull as u8) << 1) | ((smooth as u8) << 2) | (effective_lod(job) << 3) | ((special.is_some() as u8) << 5)
        };

        let mut out: Vec<Option<Arc<PackedMesh>>> = vec![None; jobs.len()];
        let mut versions: Vec<u64> = Vec::new();
        let mut missing: Vec<usize> = Vec::new();

        if caching {
            let version_of = |job: &MeshJob<'_>| job.version.unwrap_or_else(|| mesh_cache::auto_version(job));
            versions = if parallel {
                run(|| par::map_slice(jobs, 1, version_of))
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
                par::map_slice(&missing, 1, |&i| mesh_one(&jobs[i], props, greedy, cull, smooth, Execution::Sequential, special))
            })
        } else {
            missing
                .iter()
                .map(|&i| mesh_one(&jobs[i], props, greedy, cull, smooth, Execution::Sequential, special))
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

    // v4: terrain mesh (special blocks removed) + the mesh of those special blocks, per section.
    #[derive(Clone, Debug, Default)]
    pub struct SectionMeshes {
        pub terrain: Arc<PackedMesh>,
        pub special: Arc<MaterialMesh>,
    }

    fn build_special(jobs: &[MeshJob<'_>], props: &BlockProps, registry: &SpecialRegistry) -> Vec<Arc<MaterialMesh>> {
        let smooth = config::enabled(config::SMOOTH_LIGHTING);
        let caching = config::enabled(config::MESH_CACHING);
        let parallel = config::enabled(config::PARALLEL);
        // Far sections keep only their fluids.
        let mode_of = |job: &MeshJob<'_>| -> u8 { (smooth as u8) | (((effective_lod(job) > 0) as u8) << 1) };
        let one = |job: &MeshJob<'_>| -> Arc<MaterialMesh> {
            Arc::new(special_blocks::mesh_section(
                job.section,
                &job.neighbors,
                props,
                registry,
                job.light,
                smooth,
                effective_lod(job) > 0,
            ))
        };
        let mut out: Vec<Option<Arc<MaterialMesh>>> = vec![None; jobs.len()];
        let mut versions = vec![0u64; jobs.len()];
        let mut missing: Vec<usize> = Vec::new();
        if caching {
            let cache = lock_special();
            for (i, job) in jobs.iter().enumerate() {
                versions[i] = job.version.unwrap_or_else(|| mesh_cache::auto_version(job));
                match cache.get(&job.pos) {
                    Some(e) if e.version == versions[i] && e.mode == mode_of(job) => out[i] = Some(Arc::clone(&e.mesh)),
                    _ => missing.push(i),
                }
            }
        } else {
            missing.extend(0..jobs.len());
        }
        let built: Vec<Arc<MaterialMesh>> = if parallel {
            run(|| par::map_slice(&missing, 1, |&i| one(&jobs[i])))
        } else {
            missing.iter().map(|&i| one(&jobs[i])).collect()
        };
        let mut quads = 0u64;
        {
            let mut cache = if caching { Some(lock_special()) } else { None };
            for (&i, mesh) in missing.iter().zip(built) {
                quads += (mesh.opaque.vertex_count() + mesh.translucent.vertex_count()) as u64 / 4;
                if let Some(cache) = cache.as_mut() {
                    if cache.len() >= SPECIAL_CAPACITY {
                        cache.clear();
                    }
                    cache.insert(
                        jobs[i].pos,
                        SpecialEntry { version: versions[i], mode: mode_of(&jobs[i]), mesh: Arc::clone(&mesh) },
                    );
                }
                out[i] = Some(mesh);
            }
        }
        stats::record_special(quads);
        out.into_iter().map(|m| m.unwrap_or_default()).collect()
    }

    // The v4 mesher entry point. With the Special block optimization ON (and special blocks registered)
    // fluids / plants / stairs ... are meshed apart; OFF: they are meshed like any other block.
    // `props` must have the special ids marked non-opaque (`SpecialRegistry::apply_to_props`).
    pub fn build_all(jobs: &[MeshJob<'_>], props: &BlockProps, registry: &SpecialRegistry) -> Vec<SectionMeshes> {
        if !config::enabled(config::SPECIAL_BLOCKS) || registry.is_empty() {
            return build_meshes(jobs, props)
                .into_iter()
                .map(|terrain| SectionMeshes { terrain, special: Arc::default() })
                .collect();
        }
        let terrain = build_meshes_with(jobs, props, Some(registry));
        let special = build_special(jobs, props, registry);
        terrain.into_iter().zip(special).map(|(terrain, special)| SectionMeshes { terrain, special }).collect()
    }

    // v4: `plan_draws` including the special-block batches (`BatchPlan::special_opaque / special_translucent`).
    pub fn plan_draws_all(camera: [f64; 3], meshes: &[([i32; 3], SectionMeshes)], props: &BlockProps) -> BatchPlan {
        let batched = config::enabled(config::DRAW_BATCHING);
        let split = |(_, m): &([i32; 3], SectionMeshes)| draw_batcher::split_material(&m.terrain, props);
        let parts: Vec<MaterialMesh> = if config::enabled(config::PARALLEL) {
            run(|| par::map_slice(meshes, 1, split))
        } else {
            meshes.iter().map(split).collect()
        };
        let mut batcher = DrawBatcher::new(camera);
        for ((pos, m), part) in meshes.iter().zip(&parts) {
            batcher.add(*pos, part);
            batcher.add_special(*pos, &m.special);
        }
        let plan = batcher.build(batched);
        stats::record_draws(plan.draw_calls_unbatched as u64, plan.draw_calls as u64);
        plan
    }

    // v3: one frame's draw plan. Splits every mesh by material (do it once per upload in real code),
    // sorts opaque front-to-back / translucent back-to-front and builds the indirect draw buffers.
    // With the Draw batching option OFF the plan holds the same commands but `draw_calls` counts one
    // call per section and material, so the HUD shows what batching saves.
    pub fn plan_draws(camera: [f64; 3], meshes: &[([i32; 3], Arc<PackedMesh>)], props: &BlockProps) -> BatchPlan {
        let batched = config::enabled(config::DRAW_BATCHING);
        let split = |(_, mesh): &([i32; 3], Arc<PackedMesh>)| draw_batcher::split_material(mesh, props);
        let parts: Vec<MaterialMesh> = if config::enabled(config::PARALLEL) {
            run(|| par::map_slice(meshes, 1, split))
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
// v4: fluids and non-cubic blocks (water / lava levels, cross plants, slabs, stairs, fences)
// ---------------------------------------------------------------------------------------------
// These blocks never enter the cube meshers: `SpecialRegistry::strip` turns them into air for
// face culling / greedy meshing / LOD, so they are neither merged into big quads nor hide the faces of
// the solid blocks behind them. They get their own small mesh with fractional (1/16 block) positions
// and the same smooth light as the terrain.
pub mod special_blocks {
    use super::draw_batcher::MaterialMesh;
    use super::greedy_mesh::{light_at, valid_light};
    use super::section::{BlockId, BlockProps, Face, Neighbors, Section, AIR, SIZE};
    use super::vertex_pack::{Indices, PackedMesh};

    pub const FAMILY_WATER: u8 = 0;
    pub const FAMILY_LAVA: u8 = 1;
    // Bytes per special vertex (one u64, like the terrain vertex).
    pub const STRIDE_BYTES: usize = 8;
    // `face` value of vertices that belong to no cube side (cross models).
    pub const NO_FACE: u8 = 6;

    // u64 layout of a special vertex (lo = bits 0..32, hi = bits 32..64 in the shader):
    //   0..9 x   9..18 y   18..27 z     section-local position in 1/16 block, 0..=256
    //   27..30 face (0..5 = Face, 6 = none)   30..35 u   35..40 v   (texture, 0..=16)
    //   40..48 light (sky << 4 | block, smoothed per vertex)   48..64 block id
    pub const WGSL_UNPACK: &str = "struct SpecialVertex { pos: vec3<f32>, face: u32, uv: vec2<f32>, light: u32, block: u32 };\n\
fn unpack_special(lo: u32, hi: u32) -> SpecialVertex {\n\
    var v: SpecialVertex;\n\
    v.pos = vec3<f32>(f32(lo & 511u), f32((lo >> 9u) & 511u), f32((lo >> 18u) & 511u)) / 16.0;\n\
    v.face = (lo >> 27u) & 7u;\n\
    v.uv = vec2<f32>(f32(((lo >> 30u) & 3u) | ((hi & 7u) << 2u)), f32((hi >> 3u) & 31u));\n\
    v.light = (hi >> 8u) & 255u;\n\
    v.block = (hi >> 16u) & 65535u;\n\
    return v;\n\
}\n";

    // What a registered block id looks like.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Shape {
        // level 0 = source, 1..=7 flowing (lower and lower), 8 = falling (full height).
        Fluid { family: u8, level: u8 },
        // Two crossed diagonal quads (grass, flowers, saplings, sugar cane).
        Cross,
        Slab { top: bool },
        // `facing` is the side of the tall back half.
        Stairs { facing: Face, top: bool },
        // Post plus arms towards neighbouring fences and solid blocks.
        Fence,
    }

    impl Shape {
        pub fn is_fluid(self) -> bool {
            matches!(self, Shape::Fluid { .. })
        }

        // Water-like fluids blend; everything else is drawn in the opaque (alpha tested) batch.
        pub fn translucent(self) -> bool {
            match self {
                Shape::Fluid { family, .. } => family != FAMILY_LAVA,
                _ => false,
            }
        }
    }

    // Vanilla weighting: nearly full blocks count ten times, so a source next to air stays high.
    fn weigh(sum: &mut i32, weight: &mut i32, height: i32) {
        if height >= 13 {
            *sum += height * 10;
            *weight += 10;
        } else {
            *sum += height;
            *weight += 1;
        }
    }

    // Height of a fluid block's own surface in 1/16 block (source = 14, falling = 16).
    pub fn fluid_height16(level: u8) -> i32 {
        if level >= 8 { 16 } else { ((8 - level as i32) * 16 + 4) / 9 }
    }

    // Block ids that need their own mesh. slots[id] = 0 (plain cube) or shape index + 1.
    #[derive(Clone)]
    pub struct SpecialRegistry {
        slots: Box<[u16]>,
        shapes: Vec<Shape>,
        ids: Vec<BlockId>,
    }

    impl Default for SpecialRegistry {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SpecialRegistry {
        pub fn new() -> Self {
            Self { slots: vec![0; 65536].into_boxed_slice(), shapes: Vec::new(), ids: Vec::new() }
        }

        pub fn register(&mut self, id: BlockId, shape: Shape) {
            if id == AIR {
                return;
            }
            let slot = match self.shapes.iter().position(|s| *s == shape) {
                Some(i) => i,
                None => {
                    self.shapes.push(shape);
                    self.shapes.len() - 1
                }
            };
            if self.slots[id as usize] == 0 {
                self.ids.push(id);
            }
            self.slots[id as usize] = slot as u16 + 1;
        }

        pub fn unregister(&mut self, id: BlockId) {
            if self.slots[id as usize] != 0 {
                self.slots[id as usize] = 0;
                self.ids.retain(|&i| i != id);
            }
        }

        #[inline(always)]
        pub fn get(&self, id: BlockId) -> Option<Shape> {
            match self.slots[id as usize] {
                0 => None,
                slot => self.shapes.get(slot as usize - 1).copied(),
            }
        }

        #[inline(always)]
        pub fn is_special(&self, id: BlockId) -> bool {
            self.slots[id as usize] != 0
        }

        pub fn len(&self) -> usize {
            self.ids.len()
        }

        pub fn is_empty(&self) -> bool {
            self.ids.is_empty()
        }

        pub fn ids(&self) -> &[BlockId] {
            &self.ids
        }

        // Special blocks never hide a neighbour's face and never merge with their own kind.
        pub fn apply_to_props(&self, props: &mut BlockProps) {
            for &id in &self.ids {
                props.set_opaque(id, false);
                props.set_cull_same(id, false);
            }
        }

        pub fn contains_special(&self, section: &Section) -> bool {
            !self.is_empty() && section.blocks().iter().any(|&b| self.is_special(b))
        }

        // The section as the cube meshers must see it: special blocks are air. None = nothing to strip.
        pub fn strip(&self, section: &Section) -> Option<Section> {
            if !self.contains_special(section) {
                return None;
            }
            let blocks: Vec<BlockId> =
                section.blocks().iter().map(|&b| if self.is_special(b) { AIR } else { b }).collect();
            Section::from_blocks(blocks)
        }
    }

    // Shape of a block from its registry name and state properties (as in the block's JSON).
    pub fn classify(name: &str, state: &[(&str, &str)]) -> Option<Shape> {
        let name = name.strip_prefix("minecraft:").unwrap_or(name);
        let prop = |key: &str| state.iter().find(|(k, _)| *k == key).map(|(_, v)| *v);
        let horizontal = |value: Option<&str>| match value {
            Some("north") => Some(Face::NegZ),
            Some("south") => Some(Face::PosZ),
            Some("west") => Some(Face::NegX),
            Some("east") => Some(Face::PosX),
            _ => None,
        };
        if name == "water" || name == "lava" {
            let raw: u8 = prop("level").and_then(|v| v.parse().ok()).unwrap_or(0);
            let level = if raw == 0 { 0 } else if raw < 8 { raw } else { 8 };
            let family = if name == "water" { FAMILY_WATER } else { FAMILY_LAVA };
            return Some(Shape::Fluid { family, level });
        }
        if name.ends_with("_stairs") {
            return Some(Shape::Stairs { facing: horizontal(prop("facing"))?, top: prop("half") == Some("top") });
        }
        if name.ends_with("_slab") {
            return match prop("type") {
                Some("top") => Some(Shape::Slab { top: true }),
                Some("double") => None,
                _ => Some(Shape::Slab { top: false }),
            };
        }
        if name.ends_with("_fence") {
            return Some(Shape::Fence);
        }
        const PLANTS: [&str; 20] = [
            "short_grass", "grass", "tall_grass", "fern", "large_fern", "dead_bush", "dandelion", "poppy",
            "blue_orchid", "allium", "azure_bluet", "oxeye_daisy", "cornflower", "lily_of_the_valley",
            "wither_rose", "sugar_cane", "torchflower", "pink_petals", "sunflower", "lilac",
        ];
        if PLANTS.contains(&name) || name.ends_with("_sapling") || name.ends_with("_tulip") {
            return Some(Shape::Cross);
        }
        None
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Vertex {
        // Section-local, 1/16 block, 0..=256.
        pub pos: [u16; 3],
        pub face: u8,
        pub uv: [u8; 2],
        pub light: u8,
        pub block: u16,
    }

    const fn put(value: u64, bits: u32, shift: u32) -> u64 {
        (value & ((1u64 << bits) - 1)) << shift
    }

    const fn take(packed: u64, bits: u32, shift: u32) -> u64 {
        (packed >> shift) & ((1u64 << bits) - 1)
    }

    pub const fn pack(v: Vertex) -> u64 {
        put(v.pos[0] as u64, 9, 0)
            | put(v.pos[1] as u64, 9, 9)
            | put(v.pos[2] as u64, 9, 18)
            | put(v.face as u64, 3, 27)
            | put(v.uv[0] as u64, 5, 30)
            | put(v.uv[1] as u64, 5, 35)
            | put(v.light as u64, 8, 40)
            | put(v.block as u64, 16, 48)
    }

    pub const fn unpack(bits: u64) -> Vertex {
        Vertex {
            pos: [take(bits, 9, 0) as u16, take(bits, 9, 9) as u16, take(bits, 9, 18) as u16],
            face: take(bits, 3, 27) as u8,
            uv: [take(bits, 5, 30) as u8, take(bits, 5, 35) as u8],
            light: take(bits, 8, 40) as u8,
            block: take(bits, 16, 48) as u16,
        }
    }

    #[derive(Default)]
    struct Builder {
        vertices: Vec<u64>,
        indices: Vec<u32>,
    }

    fn luminance(light: u8) -> u16 {
        (light >> 4) as u16 + (light & 15) as u16
    }

    impl Builder {
        // Corners counter-clockwise seen from outside; the diagonal follows the light (no smooth-light artefacts).
        fn quad(&mut self, v: [Vertex; 4]) {
            let base = self.vertices.len() as u32;
            self.vertices.extend(v.iter().map(|&x| pack(x)));
            let flip = luminance(v[0].light) + luminance(v[2].light) < luminance(v[1].light) + luminance(v[3].light);
            let order: [u32; 6] = if flip { [1, 2, 3, 1, 3, 0] } else { [0, 1, 2, 0, 2, 3] };
            self.indices.extend(order.iter().map(|i| base + i));
        }

        fn finish(self) -> PackedMesh {
            let indices = if self.vertices.len() <= 65536 {
                Indices::U16(self.indices.iter().map(|&i| i as u16).collect())
            } else {
                Indices::U32(self.indices)
            };
            PackedMesh { vertices: self.vertices, indices }
        }
    }

    fn box_uv(face: Face, p: [i32; 3], cell: [i32; 3]) -> [i32; 2] {
        let r = [p[0] - cell[0] * 16, p[1] - cell[1] * 16, p[2] - cell[2] * 16];
        match face {
            Face::NegX | Face::PosX => [r[2], r[1]],
            Face::NegY | Face::PosY => [r[0], r[2]],
            Face::NegZ | Face::PosZ => [r[0], r[1]],
        }
    }

    fn axis_face(axis: usize, positive: bool) -> Face {
        match (axis, positive) {
            (0, true) => Face::PosX,
            (0, false) => Face::NegX,
            (_, true) => Face::PosZ,
            (_, false) => Face::NegZ,
        }
    }

    fn only(face: Face) -> [bool; 6] {
        let mut skip = [false; 6];
        skip[face as usize] = true;
        skip
    }

    struct Ctx<'a> {
        section: &'a Section,
        nb: &'a Neighbors<'a>,
        props: &'a BlockProps,
        reg: &'a SpecialRegistry,
        light: Option<&'a [u8]>,
        smooth: bool,
    }

    impl Ctx<'_> {
        // The block at section-local `p` (one block outside on one axis is read from the neighbour section).
        fn block_at(&self, p: [i32; 3]) -> Option<BlockId> {
            let size = SIZE as i32;
            let outside = p.iter().filter(|&&v| !(0..size).contains(&v)).count();
            match outside {
                0 => Some(self.section.get(p[0] as usize, p[1] as usize, p[2] as usize)),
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
                    let q = p.map(|v| v.rem_euclid(size) as usize);
                    self.nb.get(face).map(|other| other.get(q[0], q[1], q[2]))
                }
                _ => None,
            }
        }

        fn opaque_at(&self, p: [i32; 3]) -> bool {
            self.block_at(p).is_some_and(|b| self.props.is_opaque(b))
        }

        fn fluid_of(&self, id: BlockId) -> Option<(u8, u8)> {
            match self.reg.get(id) {
                Some(Shape::Fluid { family, level }) => Some((family, level)),
                _ => None,
            }
        }

        fn same_fluid(&self, p: [i32; 3], family: u8) -> bool {
            self.block_at(p).and_then(|b| self.fluid_of(b)).is_some_and(|(f, _)| f == family)
        }

        // Light at a vertex (1/16 block coordinates): the average of the open cells around it.
        fn vertex_light(&self, cell: [i32; 3], pos: [i32; 3]) -> u8 {
            let Some(l) = self.light else {
                return 0;
            };
            let own = light_at(l, cell).unwrap_or(0xF0);
            if !self.smooth {
                return own;
            }
            let cand = |a: usize| -> [i32; 2] {
                let c = pos[a] / 16;
                if pos[a] % 16 == 0 { [c - 1, c] } else { [c, c] }
            };
            let (cx, cy, cz) = (cand(0), cand(1), cand(2));
            let (mut sky, mut blk, mut n) = (0u32, 0u32, 0u32);
            for &x in &cx {
                for &y in &cy {
                    for &z in &cz {
                        let Some(v) = light_at(l, [x, y, z]) else {
                            continue;
                        };
                        if self.props.is_opaque(self.section.get(x as usize, y as usize, z as usize)) {
                            continue;
                        }
                        sky += (v >> 4) as u32;
                        blk += (v & 15) as u32;
                        n += 1;
                    }
                }
            }
            super::average_light(sky, blk, n).unwrap_or(own)
        }

        fn vertex(&self, cell: [i32; 3], pos: [i32; 3], face: u8, uv: [i32; 2], block: BlockId) -> Vertex {
            Vertex {
                pos: pos.map(|v| v.clamp(0, 256) as u16),
                face,
                uv: uv.map(|v| v.clamp(0, 16) as u8),
                light: self.vertex_light(cell, pos),
                block,
            }
        }

        fn face_quad(&self, out: &mut Builder, cell: [i32; 3], face: Face, pts: [[i32; 3]; 4], block: BlockId) {
            out.quad(pts.map(|p| self.vertex(cell, p, face as u8, box_uv(face, p, cell), block)));
        }

        // Axis-aligned box inside the cell (min / max in 1/16 block). Faces on the cell border next to an
        // opaque block are left out, `skip` removes faces that touch another part of the same block.
        fn emit_box(&self, out: &mut Builder, cell: [i32; 3], block: BlockId, min: [i32; 3], max: [i32; 3], skip: [bool; 6]) {
            let o = [cell[0] * 16, cell[1] * 16, cell[2] * 16];
            let (x0, y0, z0) = (o[0] + min[0], o[1] + min[1], o[2] + min[2]);
            let (x1, y1, z1) = (o[0] + max[0], o[1] + max[1], o[2] + max[2]);
            for face in Face::ALL {
                if skip[face as usize] {
                    continue;
                }
                let on_border = match face {
                    Face::NegX => min[0] == 0,
                    Face::PosX => max[0] == 16,
                    Face::NegY => min[1] == 0,
                    Face::PosY => max[1] == 16,
                    Face::NegZ => min[2] == 0,
                    Face::PosZ => max[2] == 16,
                };
                let [dx, dy, dz] = face.offset();
                if on_border && self.opaque_at([cell[0] + dx, cell[1] + dy, cell[2] + dz]) {
                    continue;
                }
                let pts = match face {
                    Face::PosX => [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
                    Face::NegX => [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                    Face::PosY => [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
                    Face::NegY => [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                    Face::PosZ => [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                    Face::NegZ => [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
                };
                self.face_quad(out, cell, face, pts, block);
            }
        }

        fn shape(&self, out: &mut Builder, cell: [i32; 3], id: BlockId, shape: Shape) {
            match shape {
                Shape::Fluid { family, level } => self.fluid(out, cell, id, family, level),
                Shape::Cross => self.cross(out, cell, id),
                Shape::Slab { top } => {
                    let (a, b) = if top { (8, 16) } else { (0, 8) };
                    self.emit_box(out, cell, id, [0, a, 0], [16, b, 16], [false; 6]);
                }
                Shape::Stairs { facing, top } => self.stairs(out, cell, id, facing, top),
                Shape::Fence => self.fence(out, cell, id),
            }
        }

        // Surface height at one top corner: the average of the (up to) four cells around it, like vanilla.
        // A fluid of the same family above any of them makes the corner full height.
        fn corner_height(&self, cell: [i32; 3], sx: i32, sz: i32, family: u8, own: i32) -> i32 {
            let (mut sum, mut weight) = (0i32, 0i32);
            for (dx, dz) in [(0, 0), (sx, 0), (0, sz), (sx, sz)] {
                let p = [cell[0] + dx, cell[1], cell[2] + dz];
                if self.same_fluid([p[0], p[1] + 1, p[2]], family) {
                    return 16;
                }
                match self.block_at(p) {
                    Some(b) => match self.fluid_of(b) {
                        Some((f, level)) if f == family => weigh(&mut sum, &mut weight, fluid_height16(level)),
                        _ if self.props.is_opaque(b) => {}
                        _ => weight += 1,
                    },
                    None => weigh(&mut sum, &mut weight, own),
                }
            }
            if weight == 0 { own } else { (sum + weight / 2) / weight }
        }

        fn fluid(&self, out: &mut Builder, cell: [i32; 3], id: BlockId, family: u8, level: u8) {
            let (x0, y0, z0) = (cell[0] * 16, cell[1] * 16, cell[2] * 16);
            let (x1, z1) = (x0 + 16, z0 + 16);
            let above = [cell[0], cell[1] + 1, cell[2]];
            let below = [cell[0], cell[1] - 1, cell[2]];
            let covered = self.same_fluid(above, family);
            let own = fluid_height16(level);
            let h = |sx: i32, sz: i32| -> i32 { if covered { 16 } else { self.corner_height(cell, sx, sz, family, own) } };
            let (h00, h01, h10, h11) = (h(-1, -1), h(-1, 1), h(1, -1), h(1, 1));
            if !covered && !self.opaque_at(above) {
                let pts = [[x0, y0 + h00, z0], [x0, y0 + h01, z1], [x1, y0 + h11, z1], [x1, y0 + h10, z0]];
                self.face_quad(out, cell, Face::PosY, pts, id);
            }
            if !self.same_fluid(below, family) && !self.opaque_at(below) {
                let pts = [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]];
                self.face_quad(out, cell, Face::NegY, pts, id);
            }
            for face in [Face::NegX, Face::PosX, Face::NegZ, Face::PosZ] {
                let [dx, _, dz] = face.offset();
                let n = [cell[0] + dx, cell[1], cell[2] + dz];
                if self.same_fluid(n, family) || self.opaque_at(n) {
                    continue;
                }
                let pts = match face {
                    Face::PosX => [[x1, y0, z0], [x1, y0 + h10, z0], [x1, y0 + h11, z1], [x1, y0, z1]],
                    Face::NegX => [[x0, y0, z0], [x0, y0, z1], [x0, y0 + h01, z1], [x0, y0 + h00, z0]],
                    Face::PosZ => [[x0, y0, z1], [x1, y0, z1], [x1, y0 + h11, z1], [x0, y0 + h01, z1]],
                    _ => [[x1, y0, z0], [x0, y0, z0], [x0, y0 + h00, z0], [x1, y0 + h10, z0]],
                };
                self.face_quad(out, cell, face, pts, id);
            }
        }

        // Two diagonal planes, each emitted for both sides (no dependence on the cull mode).
        fn cross(&self, out: &mut Builder, cell: [i32; 3], id: BlockId) {
            let (x, y, z) = (cell[0] * 16, cell[1] * 16, cell[2] * 16);
            let (a, b) = (1, 15);
            let planes = [
                [[x + a, y, z + a], [x + b, y, z + b], [x + b, y + 16, z + b], [x + a, y + 16, z + a]],
                [[x + b, y, z + a], [x + a, y, z + b], [x + a, y + 16, z + b], [x + b, y + 16, z + a]],
            ];
            let uvs = [[0, 0], [16, 0], [16, 16], [0, 16]];
            for pts in planes {
                let front: [Vertex; 4] = std::array::from_fn(|i| self.vertex(cell, pts[i], NO_FACE, uvs[i], id));
                out.quad(front);
                out.quad([front[3], front[2], front[1], front[0]]);
            }
        }

        // Three boxes that do not overlap: front step, back step and the tall back half.
        fn stairs(&self, out: &mut Builder, cell: [i32; 3], id: BlockId, facing: Face, top: bool) {
            let (axis, positive) = match facing {
                Face::PosX => (0, true),
                Face::NegX => (0, false),
                Face::PosZ => (2, true),
                Face::NegZ => (2, false),
                _ => (0, true),
            };
            let (back, front) = if positive { ([8, 16], [0, 8]) } else { ([0, 8], [8, 16]) };
            let (low, high) = if top { ([8, 16], [0, 8]) } else { ([0, 8], [8, 16]) };
            let part = |range: [i32; 2], y: [i32; 2]| -> ([i32; 3], [i32; 3]) {
                let (mut min, mut max) = ([0, y[0], 0], [16, y[1], 16]);
                min[axis] = range[0];
                max[axis] = range[1];
                (min, max)
            };
            let toward_back = axis_face(axis, positive);
            let toward_front = axis_face(axis, !positive);
            // The faces of the low / high halves that touch each other.
            let (low_contact, high_contact) = if top { (Face::NegY, Face::PosY) } else { (Face::PosY, Face::NegY) };
            let (min, max) = part(front, low);
            self.emit_box(out, cell, id, min, max, only(toward_back));
            let (min, max) = part(back, low);
            let mut skip = only(toward_front);
            skip[low_contact as usize] = true;
            self.emit_box(out, cell, id, min, max, skip);
            let (min, max) = part(back, high);
            self.emit_box(out, cell, id, min, max, only(high_contact));
        }

        fn fence(&self, out: &mut Builder, cell: [i32; 3], id: BlockId) {
            self.emit_box(out, cell, id, [6, 0, 6], [10, 16, 10], [false; 6]);
            for face in [Face::NegX, Face::PosX, Face::NegZ, Face::PosZ] {
                let [dx, _, dz] = face.offset();
                let n = [cell[0] + dx, cell[1], cell[2] + dz];
                let connects = self
                    .block_at(n)
                    .is_some_and(|b| self.props.is_opaque(b) || matches!(self.reg.get(b), Some(Shape::Fence)));
                if !connects {
                    continue;
                }
                let axis = if dx != 0 { 0 } else { 2 };
                let mut skip = only(face);
                skip[(face as usize) ^ 1] = true;
                for (bottom, topy) in [(6, 9), (12, 15)] {
                    let (mut min, mut max) = ([7, bottom, 7], [9, topy, 9]);
                    if dx + dz > 0 {
                        min[axis] = 10;
                        max[axis] = 16;
                    } else {
                        min[axis] = 0;
                        max[axis] = 6;
                    }
                    self.emit_box(out, cell, id, min, max, skip);
                }
            }
        }
    }

    // Meshes the fluids and non-cubic blocks of one section: opaque (alpha tested) and translucent parts.
    // `section` must be the ORIGINAL section (special blocks included); `fluids_only` is for far LOD levels.
    pub fn mesh_section(
        section: &Section,
        nb: &Neighbors<'_>,
        props: &BlockProps,
        reg: &SpecialRegistry,
        light: Option<&[u8]>,
        smooth: bool,
        fluids_only: bool,
    ) -> MaterialMesh {
        if !reg.contains_special(section) {
            return MaterialMesh::default();
        }
        let ctx = Ctx { section, nb, props, reg, light: valid_light(light), smooth };
        let (mut opaque, mut translucent) = (Builder::default(), Builder::default());
        for y in 0..SIZE {
            for z in 0..SIZE {
                for x in 0..SIZE {
                    let id = section.get(x, y, z);
                    let Some(shape) = reg.get(id) else {
                        continue;
                    };
                    if fluids_only && !shape.is_fluid() {
                        continue;
                    }
                    let out = if shape.translucent() { &mut translucent } else { &mut opaque };
                    ctx.shape(out, [x as i32, y as i32, z as i32], id, shape);
                }
            }
        }
        MaterialMesh { opaque: opaque.finish(), translucent: translucent.finish() }
    }
}

// ---------------------------------------------------------------------------------------------
// v4: GPU arena (sub-allocation inside a few big vertex / index buffers)
// ---------------------------------------------------------------------------------------------
// Instead of creating and destroying one wgpu::Buffer per section mesh, meshes are carved out of big
// pages (default 64 MiB vertex / 32 MiB index). The arena is a pure allocator: it never touches wgpu.
// It hands out (page, offset) pairs and queues the bytes to upload; `flush` replays that on any
// `GpuBackend` (the render hook implements it with `device.create_buffer` + `queue.write_buffer`).
// Freed ranges are only reused after FRAMES_IN_FLIGHT frames (ring behaviour): the GPU may still read them.
pub mod gpu_arena {
    use super::draw_batcher::DrawIndexedIndirect;
    use super::vertex_pack::{Indices, PackedMesh, STRIDE_BYTES};
    use std::collections::VecDeque;

    pub const VERTEX_PAGE_BYTES: u64 = 16 << 20;
    pub const INDEX_PAGE_BYTES: u64 = 8 << 20;
    pub const MAX_PAGES: usize = 8;
    pub const FRAMES_IN_FLIGHT: u64 = 3;
    // Bytes of mesh data written to the GPU per frame and arena (the rest waits for the next frames).
    pub const UPLOAD_BUDGET_BYTES: u64 = 2 << 20;
    // Offsets and sizes are multiples of this (wgpu COPY_BUFFER_ALIGNMENT is 4; vertices are 8 bytes).
    pub const ALIGN: u64 = 8;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum BufferKind {
        Vertex,
        Index,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Allocation {
        pub page: u32,
        pub offset: u64,
        pub size: u64,
    }

    const fn align_up(value: u64) -> u64 {
        value.div_ceil(ALIGN) * ALIGN
    }

    struct Page {
        capacity: u64,
        // Free ranges (offset, size) sorted by offset, never touching each other.
        free: Vec<(u64, u64)>,
        used: u64,
    }

    impl Page {
        fn new(capacity: u64) -> Self {
            Self { capacity, free: vec![(0, capacity)], used: 0 }
        }

        fn alloc(&mut self, size: u64) -> Option<u64> {
            let i = self.free.iter().position(|&(_, len)| len >= size)?;
            let (offset, len) = self.free[i];
            if len == size {
                self.free.remove(i);
            } else {
                self.free[i] = (offset + size, len - size);
            }
            self.used += size;
            Some(offset)
        }

        fn release(&mut self, offset: u64, size: u64) {
            self.used = self.used.saturating_sub(size);
            let at = self.free.partition_point(|&(o, _)| o < offset);
            self.free.insert(at, (offset, size));
            // Merge with the next, then with the previous range.
            if at + 1 < self.free.len() && self.free[at].0 + self.free[at].1 == self.free[at + 1].0 {
                self.free[at].1 += self.free[at + 1].1;
                self.free.remove(at + 1);
            }
            if at > 0 && self.free[at - 1].0 + self.free[at - 1].1 == self.free[at].0 {
                self.free[at - 1].1 += self.free[at].1;
                self.free.remove(at);
            }
        }
    }

    struct Pool {
        kind: BufferKind,
        page_bytes: u64,
        pages: Vec<Page>,
    }

    impl Pool {
        fn new(kind: BufferKind, page_bytes: u64) -> Self {
            Self { kind, page_bytes, pages: Vec::new() }
        }

        // Returns the allocation and, when a new page had to be made, its request.
        fn alloc(&mut self, size: u64) -> Option<(Allocation, Option<PageRequest>)> {
            for (i, page) in self.pages.iter_mut().enumerate() {
                if let Some(offset) = page.alloc(size) {
                    return Some((Allocation { page: i as u32, offset, size }, None));
                }
            }
            if self.pages.len() >= MAX_PAGES {
                return None;
            }
            // A mesh bigger than a page gets a page of its own.
            let capacity = self.page_bytes.max(size);
            let mut page = Page::new(capacity);
            let offset = page.alloc(size)?;
            self.pages.push(page);
            let index = (self.pages.len() - 1) as u32;
            Some((
                Allocation { page: index, offset, size },
                Some(PageRequest { kind: self.kind, page: index, size: capacity }),
            ))
        }

        fn release(&mut self, a: Allocation) {
            if let Some(page) = self.pages.get_mut(a.page as usize) {
                page.release(a.offset, a.size);
            }
        }

        fn used(&self) -> u64 {
            self.pages.iter().map(|p| p.used).sum()
        }

        fn capacity(&self) -> u64 {
            self.pages.iter().map(|p| p.capacity).sum()
        }
    }

    // A GPU buffer the backend must create.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PageRequest {
        pub kind: BufferKind,
        pub page: u32,
        pub size: u64,
    }

    // Bytes for `queue.write_buffer(&page_buffer, offset, &data)`.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Upload {
        pub kind: BufferKind,
        pub page: u32,
        pub offset: u64,
        pub data: Vec<u8>,
    }

    // Implemented by the render hook on top of wgpu.
    pub trait GpuBackend {
        fn create_page(&mut self, kind: BufferKind, page: u32, size: u64);
        fn write(&mut self, kind: BufferKind, page: u32, offset: u64, data: &[u8]);
    }

    // Where one section's mesh lives.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct MeshAlloc {
        pub vertices: Allocation,
        pub indices: Allocation,
        pub vertex_count: u32,
        pub index_count: u32,
        pub u16_indices: bool,
    }

    impl MeshAlloc {
        // base_vertex for the draw: vertices of the page start at `vertices.offset / 8`.
        pub fn base_vertex(&self) -> i32 {
            (self.vertices.offset / STRIDE_BYTES as u64) as i32
        }

        pub fn first_index(&self) -> u32 {
            let stride = if self.u16_indices { 2 } else { 4 };
            (self.indices.offset / stride) as u32
        }
    }

    pub struct Arena {
        vertex: Pool,
        index: Pool,
        frame: u64,
        pending_free: VecDeque<(u64, MeshAlloc)>,
        requests: Vec<PageRequest>,
        uploads: Vec<Upload>,
    }

    impl Default for Arena {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Arena {
        pub fn new() -> Self {
            Self::with_page_sizes(VERTEX_PAGE_BYTES, INDEX_PAGE_BYTES)
        }

        pub fn with_page_sizes(vertex_page: u64, index_page: u64) -> Self {
            Self {
                vertex: Pool::new(BufferKind::Vertex, align_up(vertex_page)),
                index: Pool::new(BufferKind::Index, align_up(index_page)),
                frame: 0,
                pending_free: VecDeque::new(),
                requests: Vec::new(),
                uploads: Vec::new(),
            }
        }

        // Start of a frame: ranges freed FRAMES_IN_FLIGHT frames ago become reusable.
        pub fn begin_frame(&mut self, frame: u64) {
            self.frame = frame;
            while let Some(&(freed, alloc)) = self.pending_free.front() {
                if freed + FRAMES_IN_FLIGHT > frame {
                    break;
                }
                self.pending_free.pop_front();
                self.vertex.release(alloc.vertices);
                self.index.release(alloc.indices);
            }
        }

        // Places a mesh in the arena and queues its upload. None: empty mesh or the arena is full
        // (the caller then keeps the vanilla path for that section).
        pub fn alloc_mesh(&mut self, mesh: &PackedMesh) -> Option<MeshAlloc> {
            if mesh.is_empty() || mesh.indices.is_empty() {
                return None;
            }
            let vertex_data = mesh.vertex_bytes();
            let index_data = mesh.index_bytes();
            let vertex_size = align_up(vertex_data.len() as u64);
            let index_size = align_up(index_data.len() as u64);
            let (vertices, vertex_request) = self.vertex.alloc(vertex_size)?;
            let Some((indices, index_request)) = self.index.alloc(index_size) else {
                self.vertex.release(vertices);
                return None;
            };
            self.requests.extend(vertex_request);
            self.requests.extend(index_request);
            self.uploads.push(Upload { kind: BufferKind::Vertex, page: vertices.page, offset: vertices.offset, data: pad(vertex_data) });
            self.uploads.push(Upload { kind: BufferKind::Index, page: indices.page, offset: indices.offset, data: pad(index_data) });
            Some(MeshAlloc {
                vertices,
                indices,
                vertex_count: mesh.vertex_count(),
                index_count: mesh.index_count(),
                u16_indices: matches!(mesh.indices, Indices::U16(_)),
            })
        }

        // The mesh is replaced or its section unloaded: the range returns to the pool a few frames later.
        pub fn free_mesh(&mut self, alloc: MeshAlloc) {
            self.pending_free.push_back((self.frame, alloc));
        }

        pub fn take_uploads(&mut self) -> (Vec<PageRequest>, Vec<Upload>) {
            (std::mem::take(&mut self.requests), std::mem::take(&mut self.uploads))
        }

        // Creates the new pages and writes everything queued; returns the number of writes.
        pub fn flush(&mut self, backend: &mut impl GpuBackend) -> usize {
            self.flush_budgeted(backend, u64::MAX)
        }

        // v6.0: like `flush`, but writes at most about `budget` bytes (at least one upload, so progress is certain);
        // the rest stays queued in order and goes out on the next frames. v5.x pushed every queued upload in the
        // frame the world loaded, thousands of `write_buffer` calls at once (a huge staging allocation and a long stall).
        pub fn flush_budgeted(&mut self, backend: &mut impl GpuBackend, budget: u64) -> usize {
            let (requests, mut uploads) = self.take_uploads();
            for r in &requests {
                backend.create_page(r.kind, r.page, r.size);
            }
            let mut bytes = 0u64;
            let mut count = 0;
            while count < uploads.len() {
                if count > 0 && bytes >= budget {
                    break;
                }
                let u = &uploads[count];
                backend.write(u.kind, u.page, u.offset, &u.data);
                bytes += u.data.len() as u64;
                count += 1;
            }
            // Nothing was queued meanwhile (`take_uploads` emptied the queue), so the rest simply goes back.
            self.uploads = uploads.split_off(count);
            count
        }

        pub fn queued_uploads(&self) -> usize {
            self.uploads.len()
        }

        pub fn used_bytes(&self) -> u64 {
            self.vertex.used() + self.index.used()
        }

        pub fn capacity_bytes(&self) -> u64 {
            self.vertex.capacity() + self.index.capacity()
        }

        pub fn page_count(&self) -> usize {
            self.vertex.pages.len() + self.index.pages.len()
        }

        pub fn usage_percent(&self) -> f32 {
            let capacity = self.capacity_bytes();
            if capacity == 0 { 0.0 } else { self.used_bytes() as f32 * 100.0 / capacity as f32 }
        }
    }

    // Upload sizes are multiples of ALIGN (wgpu requires multiples of 4).
    fn pad(mut data: Vec<u8>) -> Vec<u8> {
        let len = align_up(data.len() as u64) as usize;
        data.resize(len, 0);
        data
    }

    // Draws that read the same pair of pages and the same index format: one multi_draw_indexed_indirect each.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct ArenaBatch {
        pub vertex_page: u32,
        pub index_page: u32,
        pub u16_indices: bool,
        pub commands: Vec<DrawIndexedIndirect>,
        // vec4 per draw: camera-relative section origin, as in `MaterialBatch::origins`.
        pub origins: Vec<[f32; 4]>,
    }

    impl ArenaBatch {
        pub fn command_bytes(&self) -> Vec<u8> {
            self.commands.iter().flat_map(|c| c.to_bytes()).collect()
        }
    }

    // Groups the visible sections (in drawing order) by page pair. `origin` is `vertex_pack::section_offset`.
    pub fn build_batches(items: &[([f32; 3], MeshAlloc)]) -> Vec<ArenaBatch> {
        let mut batches: Vec<ArenaBatch> = Vec::new();
        for (origin, mesh) in items {
            let key = (mesh.vertices.page, mesh.indices.page, mesh.u16_indices);
            let at = match batches.iter().position(|b| (b.vertex_page, b.index_page, b.u16_indices) == key) {
                Some(i) => i,
                None => {
                    batches.push(ArenaBatch { vertex_page: key.0, index_page: key.1, u16_indices: key.2, ..ArenaBatch::default() });
                    batches.len() - 1
                }
            };
            let batch = &mut batches[at];
            batch.commands.push(DrawIndexedIndirect {
                index_count: mesh.index_count,
                instance_count: 1,
                first_index: mesh.first_index(),
                base_vertex: mesh.base_vertex(),
                first_instance: batch.origins.len() as u32,
            });
            batch.origins.push([origin[0], origin[1], origin[2], 0.0]);
        }
        batches
    }
}

// ---------------------------------------------------------------------------------------------
// v5.2: circuit breaker. A slow-frame streak (the "1 FPS" case) or a panic in any hook switches the whole
// pipeline off (safe mode = plain Horizon) instead of freezing or crashing the game. Any click on the mod's
// settings page (or F9) resets it and tries again.
// ---------------------------------------------------------------------------------------------
pub mod guard {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};

    // A frame slower than this counts as "slow" ...
    pub const SLOW_FRAME_MS: f32 = 250.0;
    // ... and this many in a row (while the pipeline holds meshes) trip the breaker.
    pub const SLOW_FRAMES_LIMIT: u32 = 20;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Reason {
        None,
        SlowFrames,
        Panic,
    }

    impl Reason {
        const fn from_u8(v: u8) -> Self {
            match v {
                1 => Reason::SlowFrames,
                2 => Reason::Panic,
                _ => Reason::None,
            }
        }
    }

    pub struct Breaker {
        reason: AtomicU8,
        slow_run: AtomicU32,
    }

    impl Default for Breaker {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Breaker {
        pub const fn new() -> Self {
            Self { reason: AtomicU8::new(0), slow_run: AtomicU32::new(0) }
        }

        pub fn reason(&self) -> Reason {
            Reason::from_u8(self.reason.load(Ordering::Relaxed))
        }

        pub fn tripped(&self) -> bool {
            self.reason() != Reason::None
        }

        // The first reason wins.
        pub fn trip(&self, reason: Reason) {
            let code = match reason {
                Reason::None => return,
                Reason::SlowFrames => 1,
                Reason::Panic => 2,
            };
            let _ = self.reason.compare_exchange(0, code, Ordering::Relaxed, Ordering::Relaxed);
        }

        pub fn reset(&self) {
            self.reason.store(0, Ordering::Relaxed);
            self.slow_run.store(0, Ordering::Relaxed);
        }

        // One finished frame. `loaded`: the pipeline holds meshes (frames slow for other reasons, e.g. the loading
        // screen, are not blamed on the mod). True when this frame tripped the breaker.
        pub fn observe(&self, frame_ms: f32, loaded: bool) -> bool {
            if self.tripped() {
                return false;
            }
            if loaded && frame_ms > SLOW_FRAME_MS {
                if self.slow_run.fetch_add(1, Ordering::Relaxed) + 1 >= SLOW_FRAMES_LIMIT {
                    self.trip(Reason::SlowFrames);
                    return true;
                }
            } else {
                self.slow_run.store(0, Ordering::Relaxed);
            }
            false
        }

        // Runs a hook body; a panic trips the breaker instead of unwinding into the game.
        pub fn run<R>(&self, work: impl FnOnce() -> R) -> Option<R> {
            match catch_unwind(AssertUnwindSafe(work)) {
                Ok(value) => Some(value),
                Err(_) => {
                    self.trip(Reason::Panic);
                    None
                }
            }
        }
    }

    static BREAKER: Breaker = Breaker::new();

    pub fn tripped() -> bool {
        BREAKER.tripped()
    }

    pub fn reset() {
        BREAKER.reset();
    }

    pub fn observe(frame_ms: f32) -> bool {
        let tripped = BREAKER.observe(frame_ms, super::pipeline::resident_hint() > 0);
        if tripped {
            super::pipeline::release_all();
        }
        tripped
    }

    // Hook bodies go through this: a panic trips the breaker and releases everything.
    pub fn run<R>(work: impl FnOnce() -> R) -> Option<R> {
        let out = BREAKER.run(work);
        if out.is_none() {
            super::pipeline::release_all();
        }
        out
    }

    pub fn status() -> Option<&'static str> {
        match BREAKER.reason() {
            Reason::None => None,
            Reason::SlowFrames => Some("SAFE MODE: frames too slow, optimizer paused"),
            Reason::Panic => Some("SAFE MODE: internal error, optimizer paused"),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// v4: automatic wiring (mesher hook -> resident meshes -> GPU arena -> per-frame draw lists)
// ---------------------------------------------------------------------------------------------
// The mixin hooks call this module and nothing else:
//   mesher hook  (Mesher::mesh, RETURN)   -> `on_section_meshed`   builds + stores + uploads the meshes
//   block hook   (Game::set_block, HEAD)  -> `on_block_changed`    drops the stale meshes
//   render hook  (Renderer::draw_frame)   -> `begin_frame`         flushes uploads, publishes the FramePlan
//   tables hook  (MeshTables::new, RETURN)-> `configure_tables`    opacity + fluid / shape tables
pub mod pipeline {
    use super::draw_batcher::{self, DrawIndexedIndirect, MaterialMesh};
    use super::engine::{self, SectionMeshes};
    use super::gpu_arena::{self, Arena, ArenaBatch, GpuBackend, MeshAlloc};
    use super::greedy_mesh::MeshJob;
    use super::section::{index, BlockId, BlockProps, Face, Neighbors, Section, VOLUME};
    use super::special_blocks::{Shape, SpecialRegistry};
    use super::stats;
    use super::vertex_pack;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

    // What the hooks know about one block state.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct BlockTraits {
        pub opaque: bool,
        // Translucent blocks that hide the shared face between two of themselves (glass, leaves, ice).
        pub hides_same: bool,
        pub shape: Option<Shape>,
    }

    struct Tables {
        props: BlockProps,
        registry: SpecialRegistry,
    }

    fn tables() -> &'static RwLock<Tables> {
        static TABLES: OnceLock<RwLock<Tables>> = OnceLock::new();
        TABLES.get_or_init(|| RwLock::new(Tables { props: BlockProps::new(), registry: SpecialRegistry::new() }))
    }

    static ACTIVE: AtomicBool = AtomicBool::new(true);

    // v6.0: does Horizon's renderer actually DRAW what this pipeline builds? In the pinned Horizon revision it does
    // not: nothing reads `latest()` (the draw code still uses Horizon's own meshes). v5.x nevertheless re-meshed every
    // section a second time on the mesher threads, copied the result into CPU arenas and uploaded it to the GPU every
    // frame, for output that was never drawn: that duplicate work (plus a few hundred MiB of RAM / VRAM) is what made
    // Windows builds crawl and then crash. Until a Horizon revision consumes the plan, the hooks stay idle.
    // Developers can still exercise the full pipeline with the environment variable HOMIUM_EXPERIMENTAL_PIPELINE=1.
    pub const RENDERER_CONSUMES_PLAN: bool = false;

    fn experimental() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("HOMIUM_EXPERIMENTAL_PIPELINE").is_some_and(|v| v != "0"))
    }

    // True when the mesher / render hooks should do any work at all. One relaxed atomic load on the hot path.
    pub fn engaged() -> bool {
        (RENDERER_CONSUMES_PLAN || experimental()) && active()
    }

    // The whole pipeline can be paused (the hooks then return immediately).
    pub fn set_active(on: bool) {
        ACTIVE.store(on, Ordering::Relaxed);
    }

    // v5.2: also false while the circuit breaker is tripped (safe mode).
    pub fn active() -> bool {
        ACTIVE.load(Ordering::Relaxed) && !super::guard::tripped()
    }

    // v5.2 limits. Sections farther than the render distance + EVICT_MARGIN leave the arena (they used to stay
    // forever: the arena filled up, the per-frame loop grew without bound and the game ended in an OOM crash).
    pub const EVICT_MARGIN: f64 = 4.0;
    pub const MAX_RESIDENT: usize = 9000;
    static RESIDENT: AtomicUsize = AtomicUsize::new(0);

    // How many sections hold arena memory right now (lock-free, for the circuit breaker).
    pub fn resident_hint() -> usize {
        RESIDENT.load(Ordering::Relaxed)
    }

    // Which resident sections must leave: everything beyond `limit2` (squared blocks), then the farthest ones until
    // at most `cap` remain. Pure, so it can be tested without any global state.
    pub fn evict_candidates(items: &[([i32; 3], f64)], limit2: f64, cap: usize) -> Vec<[i32; 3]> {
        let mut doomed: Vec<[i32; 3]> = Vec::new();
        let mut kept: Vec<([i32; 3], f64)> = Vec::new();
        for &(pos, dist2) in items {
            if dist2 > limit2 {
                doomed.push(pos);
            } else {
                kept.push((pos, dist2));
            }
        }
        if kept.len() > cap {
            kept.sort_by(|a, b| b.1.total_cmp(&a.1));
            let excess = kept.len() - cap;
            doomed.extend(kept.into_iter().take(excess).map(|(pos, _)| pos));
        }
        doomed
    }

    // Everything the pipeline holds is dropped (safe mode, the options turned off, new block tables).
    pub fn release_all() {
        lock().clear();
    }

    // v5: the section the camera is in (set by the render hook every frame); the mesher threads read it to pick the LOD.
    static CAMERA_SECTION: [AtomicI32; 3] = [AtomicI32::new(0), AtomicI32::new(0), AtomicI32::new(0)];

    pub fn set_camera(camera: [f64; 3]) {
        for (slot, value) in CAMERA_SECTION.iter().zip(camera) {
            slot.store((value / 16.0).floor().clamp(i32::MIN as f64, i32::MAX as f64) as i32, Ordering::Relaxed);
        }
    }

    pub fn camera_section() -> [i32; 3] {
        [0, 1, 2].map(|i| CAMERA_SECTION[i].load(Ordering::Relaxed))
    }

    // The LOD level a section at `pos` gets now (0 when Distance LOD is OFF).
    pub fn lod_for(pos: [i32; 3]) -> u8 {
        engine::lod_level(pos, camera_section())
    }

    // Fills the opacity / special-shape tables once the game's block states are known.
    // Every previously built mesh is dropped (the tables changed).
    pub fn configure_tables(count: usize, describe: impl Fn(u32) -> BlockTraits) {
        let mut props = BlockProps::new();
        let mut registry = SpecialRegistry::new();
        for raw in 1..count.min(65536) {
            let t = describe(raw as u32);
            let id = raw as BlockId;
            props.set_opaque(id, t.opaque);
            props.set_cull_same(id, t.hides_same);
            if let Some(shape) = t.shape {
                registry.register(id, shape);
            }
        }
        registry.apply_to_props(&mut props);
        {
            let mut guard = tables().write().unwrap_or_else(|p| p.into_inner());
            *guard = Tables { props, registry };
        }
        engine::clear_mesh_cache();
        lock().clear();
    }

    // Registers one extra shape (stairs, fences ... by name through `special_blocks::classify`).
    pub fn register_shape(id: BlockId, shape: Shape) {
        let mut guard = tables().write().unwrap_or_else(|p| p.into_inner());
        let Tables { props, registry } = &mut *guard;
        registry.register(id, shape);
        registry.apply_to_props(props);
    }

    // Everything the mesher needs of one section, owned (the hook runs on a worker thread).
    pub struct SectionSnapshot {
        pub pos: [i32; 3],
        section: Section,
        // Only the layer touching this section is filled (that is all culling and AO read).
        neighbors: [Option<Section>; 6],
        light: Vec<u8>,
        version: Option<u64>,
    }

    fn to_id(raw: u32) -> BlockId {
        raw.min(u16::MAX as u32) as BlockId
    }

    impl SectionSnapshot {
        // `sample(x, y, z)` takes section-local coordinates -1..=16 and returns (block state id, packed light).
        pub fn capture(pos: [i32; 3], version: Option<u64>, sample: impl Fn(i32, i32, i32) -> (u32, u8)) -> Self {
            let mut blocks = vec![0 as BlockId; VOLUME];
            let mut light = vec![0u8; VOLUME];
            for y in 0..16usize {
                for z in 0..16usize {
                    for x in 0..16usize {
                        let (id, l) = sample(x as i32, y as i32, z as i32);
                        blocks[index(x, y, z)] = to_id(id);
                        light[index(x, y, z)] = l;
                    }
                }
            }
            let mut neighbors: [Option<Section>; 6] = Default::default();
            for face in Face::ALL {
                let [dx, dy, dz] = face.offset();
                let axis = if dx != 0 { 0 } else if dy != 0 { 1 } else { 2 };
                let positive = dx + dy + dz > 0;
                let (a, b) = match axis {
                    0 => (1, 2),
                    1 => (0, 2),
                    _ => (0, 1),
                };
                let mut layer = Section::empty();
                for u in 0..16i32 {
                    for v in 0..16i32 {
                        let mut s = [0i32; 3];
                        s[axis] = if positive { 16 } else { -1 };
                        s[a] = u;
                        s[b] = v;
                        let mut q = [0usize; 3];
                        q[axis] = if positive { 0 } else { 15 };
                        q[a] = u as usize;
                        q[b] = v as usize;
                        layer.set(q[0], q[1], q[2], to_id(sample(s[0], s[1], s[2]).0));
                    }
                }
                neighbors[face as usize] = Some(layer);
            }
            let section = Section::from_blocks(blocks).unwrap_or_else(Section::empty);
            Self { pos, section, neighbors, light, version }
        }

        fn job(&self, lod: u8) -> MeshJob<'_> {
            let mut nb = Neighbors::default();
            for face in Face::ALL {
                if let Some(s) = &self.neighbors[face as usize] {
                    nb = nb.with(face, s);
                }
            }
            MeshJob { pos: self.pos, section: &self.section, neighbors: nb, light: Some(&self.light), version: self.version, lod }
        }
    }

    // Allocation slots of one resident section.
    const TERRAIN_TRANSLUCENT: usize = 1;
    const SPECIAL_OPAQUE: usize = 2;
    const SPECIAL_TRANSLUCENT: usize = 3;

    struct Resident {
        allocs: [Option<MeshAlloc>; 4],
    }

    struct State {
        sections: HashMap<[i32; 3], Resident>,
        // Terrain vertices and special vertices have different layouts: separate arenas (separate buffers).
        terrain: Arena,
        special: Arena,
        frame: u64,
        latest: Option<Arc<FramePlan>>,
    }

    impl State {
        fn new() -> Self {
            Self { sections: HashMap::new(), terrain: Arena::new(), special: Arena::new(), frame: 0, latest: None }
        }

        fn arena_of(&mut self, slot: usize) -> &mut Arena {
            if slot < SPECIAL_OPAQUE { &mut self.terrain } else { &mut self.special }
        }

        fn forget(&mut self, pos: [i32; 3]) -> bool {
            let Some(old) = self.sections.remove(&pos) else {
                return false;
            };
            for (slot, alloc) in old.allocs.into_iter().enumerate() {
                if let Some(alloc) = alloc {
                    self.arena_of(slot).free_mesh(alloc);
                }
            }
            RESIDENT.store(self.sections.len(), Ordering::Relaxed);
            true
        }

        // v5.2: fresh arenas (the old ones also held every queued, never flushed upload).
        fn clear(&mut self) {
            self.sections.clear();
            self.terrain = Arena::new();
            self.special = Arena::new();
            self.latest = None;
            RESIDENT.store(0, Ordering::Relaxed);
        }
    }

    fn lock() -> MutexGuard<'static, State> {
        static STATE: OnceLock<Mutex<State>> = OnceLock::new();
        STATE.get_or_init(|| Mutex::new(State::new())).lock().unwrap_or_else(|p| p.into_inner())
    }

    // Mesher hook: builds the optimized terrain mesh and the fluid / special-block mesh of a section and
    // moves both into the GPU arena. Returns how many meshes went to the arena (0 = nothing to draw or arena full).
    pub fn on_section_meshed(snapshot: &SectionSnapshot, lod: u8) -> usize {
        if !active() || resident_hint() >= MAX_RESIDENT + MAX_RESIDENT / 4 {
            return 0;
        }
        let guard = tables().read().unwrap_or_else(|p| p.into_inner());
        let job = [snapshot.job(lod)];
        let built: Vec<SectionMeshes> = engine::build_all(&job, &guard.props, &guard.registry);
        let Some(meshes) = built.into_iter().next() else {
            return 0;
        };
        let terrain = draw_batcher::split_material(&meshes.terrain, &guard.props);
        drop(guard);
        let parts = [&terrain.opaque, &terrain.translucent, &meshes.special.opaque, &meshes.special.translucent];
        let mut state = lock();
        state.forget(snapshot.pos);
        let mut allocs: [Option<MeshAlloc>; 4] = [None; 4];
        let mut stored = 0;
        for (slot, mesh) in parts.into_iter().enumerate() {
            allocs[slot] = state.arena_of(slot).alloc_mesh(mesh);
            stored += allocs[slot].is_some() as usize;
        }
        state.sections.insert(snapshot.pos, Resident { allocs });
        RESIDENT.store(state.sections.len(), Ordering::Relaxed);
        stored
    }

    // Block hook: a block at world coordinates changed; the section and its neighbours are rebuilt on the
    // next mesher pass (Horizon queues that itself), their stale meshes leave the arena now.
    pub fn on_block_changed(block: [i32; 3]) {
        if !active() {
            return;
        }
        engine::on_block_changed(block);
        let section = block.map(|v| v >> 4);
        let mut state = lock();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    state.forget([section[0] + dx, section[1] + dy, section[2] + dz]);
                }
            }
        }
    }

    // A section left the loaded area.
    pub fn on_section_unloaded(pos: [i32; 3]) {
        lock().forget(pos);
    }

    // The draw lists of one frame, per material, grouped by arena pages.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct FramePlan {
        pub frame: u64,
        pub terrain_opaque: Vec<ArenaBatch>,
        pub terrain_translucent: Vec<ArenaBatch>,
        pub special_opaque: Vec<ArenaBatch>,
        pub special_translucent: Vec<ArenaBatch>,
        pub sections: u32,
        pub draw_calls_unbatched: u32,
        pub draw_calls: u32,
    }

    impl FramePlan {
        pub fn is_empty(&self) -> bool {
            self.sections == 0
        }
    }

    // Render hook (once per frame, before the world is drawn): frees old ranges, creates / fills the arena
    // buffers through `backend`, and publishes the frame's draw lists (`latest`). `visible` is the frustum
    // test (`engine::visible_sections` for a batch, or `|_| true`), `max_distance` is in sections.
    pub fn begin_frame(
        frame: u64,
        camera: [f64; 3],
        max_distance: f64,
        visible: impl Fn([i32; 3]) -> bool,
        backend: &mut impl GpuBackend,
    ) -> Arc<FramePlan> {
        let mut state = lock();
        state.frame = frame;
        state.terrain.begin_frame(frame);
        state.special.begin_frame(frame);
        state.terrain.flush_budgeted(backend, gpu_arena::UPLOAD_BUDGET_BYTES);
        state.special.flush_budgeted(backend, gpu_arena::UPLOAD_BUDGET_BYTES);
        stats::set_arena(
            state.terrain.used_bytes() + state.special.used_bytes(),
            state.terrain.capacity_bytes() + state.special.capacity_bytes(),
        );

        let limit2 = max_distance * max_distance * 256.0;
        // v5.2: far sections leave the arena, and the resident set never grows past MAX_RESIDENT.
        let evict_limit = (max_distance + EVICT_MARGIN) * (max_distance + EVICT_MARGIN) * 256.0;
        let all: Vec<([i32; 3], f64)> = state
            .sections
            .keys()
            .map(|pos| {
                let c = |a: usize| pos[a] as f64 * 16.0 + 8.0 - camera[a];
                (*pos, c(0) * c(0) + c(1) * c(1) + c(2) * c(2))
            })
            .collect();
        for pos in evict_candidates(&all, evict_limit, MAX_RESIDENT) {
            state.forget(pos);
        }
        // (distance^2, origin, allocation) per slot.
        let mut lists: [Vec<(f64, [f32; 3], MeshAlloc)>; 4] = Default::default();
        let mut sections = 0u32;
        for (pos, resident) in &state.sections {
            let center = |a: usize| pos[a] as f64 * 16.0 + 8.0 - camera[a];
            let dist2 = center(0) * center(0) + center(1) * center(1) + center(2) * center(2);
            if dist2 > limit2 || !visible(*pos) {
                continue;
            }
            sections += 1;
            let origin = vertex_pack::section_offset(*pos, camera);
            for (slot, alloc) in resident.allocs.iter().enumerate() {
                if let Some(alloc) = alloc {
                    lists[slot].push((dist2, origin, *alloc));
                }
            }
        }
        let mut plan = FramePlan { frame, sections, ..FramePlan::default() };
        let mut batches: [Vec<ArenaBatch>; 4] = Default::default();
        for (slot, list) in lists.iter_mut().enumerate() {
            // Opaque front to back (early depth rejection), translucent back to front (blending).
            let translucent = slot == TERRAIN_TRANSLUCENT || slot == SPECIAL_TRANSLUCENT;
            list.sort_by(|a, b| if translucent { b.0.total_cmp(&a.0) } else { a.0.total_cmp(&b.0) });
            let items: Vec<([f32; 3], MeshAlloc)> = list.iter().map(|&(_, o, m)| (o, m)).collect();
            batches[slot] = gpu_arena::build_batches(&items);
            plan.draw_calls_unbatched += items.len() as u32;
            plan.draw_calls += batches[slot].len() as u32;
        }
        let [a, b, c, d] = batches;
        plan.terrain_opaque = a;
        plan.terrain_translucent = b;
        plan.special_opaque = c;
        plan.special_translucent = d;
        stats::record_draws(plan.draw_calls_unbatched as u64, plan.draw_calls as u64);
        let plan = Arc::new(plan);
        state.latest = Some(Arc::clone(&plan));
        plan
    }

    // The plan the render hook published last (read it from the draw code).
    pub fn latest() -> Option<Arc<FramePlan>> {
        lock().latest.clone()
    }

    pub fn resident_sections() -> usize {
        lock().sections.len()
    }

    // The same commands as one concatenated `BatchPlan` (no arena): for backends without arena pages.
    pub fn concatenated_plan(camera: [f64; 3], meshes: &[([i32; 3], SectionMeshes)]) -> draw_batcher::BatchPlan {
        let guard = tables().read().unwrap_or_else(|p| p.into_inner());
        engine::plan_draws_all(camera, meshes, &guard.props)
    }

    // One command list for tests and tools: a command per arena draw.
    pub fn command_count(plan: &FramePlan) -> usize {
        let sum = |batches: &[ArenaBatch]| -> usize { batches.iter().map(|b| b.commands.len()).sum() };
        sum(&plan.terrain_opaque) + sum(&plan.terrain_translucent) + sum(&plan.special_opaque) + sum(&plan.special_translucent)
    }

    // Keeps the command type in the public surface of this module (the arena batches carry it).
    pub type Command = DrawIndexedIndirect;
    pub type Special = MaterialMesh;
}

// ---------------------------------------------------------------------------------------------
// Glue for the mixin hooks (kept here so it can be unit tested)
// ---------------------------------------------------------------------------------------------

// Called by the frame hook: loads the options once, tracks frame time, closes the frame's counters.
pub fn on_frame(elapsed: Duration, read: impl Fn(&str) -> Option<String>) {
    config::sync(read);
    stats::record_frame(elapsed);
    adaptive::on_frame(stats::snapshot().frame_ms);
    guard::observe(elapsed.as_secs_f32() * 1000.0);
    stats::roll();
}

// One ON/OFF button per toggle, then the LOD distance button (it cycles through config::LOD_CHOICES).
pub fn settings_buttons() -> Vec<String> {
    let mut buttons: Vec<String> = (0..config::TOGGLES.len()).map(config::label).collect();
    buttons.push(config::lod_label());
    buttons.push(config::fps_label());
    buttons.push(presets::label());
    buttons
}

// A click on any settings button: the (key, value) to keep in the game's settings.
pub fn flip_any(button: usize) -> Option<(&'static str, &'static str)> {
    if button < config::TOGGLES.len() {
        return flip(button).map(|(key, on)| (key, config::stored(on)));
    }
    match button.checked_sub(config::TOGGLES.len()) {
        Some(0) => Some((config::LOD_KEY, config::cycle_lod_distance())),
        Some(1) => Some((config::FPS_KEY, config::cycle_target_fps())),
        _ => None,
    }
}

// v5: a click on any settings button: every (key, value) to keep (the preset button changes many options at once).
pub fn click(button: usize) -> Vec<(&'static str, &'static str)> {
    guard::reset();
    if button == config::TOGGLES.len() + 2 {
        return presets::cycle();
    }
    flip_any(button).into_iter().collect()
}

// v5: the F9 key: the next preset.
pub fn cycle_preset() -> Vec<(&'static str, &'static str)> {
    guard::reset();
    presets::cycle()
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
    let frames = frame_log::summary();
    let mut lines = vec![
        format!("{NAME} {VERSION} [{}]", presets::current_name()),
        format!("{fps:.0} FPS ({:.1} ms)", s.frame_ms),
        format!("Avg {:.0} FPS | 1% low {:.0} FPS | worst {:.1} ms", frames.avg_fps(), frames.low_fps(), frames.max_ms),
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
        format!("Special blocks: {} | quads: {}", on_off(config::SPECIAL_BLOCKS), s.special_quads),
        format!(
            "Adaptive LOD: {} | target {} FPS | distance {} ch",
            on_off(config::ADAPTIVE_LOD),
            config::target_fps(),
            config::lod_distance()
        ),
        format!(
            "GPU arena: {:.1}/{:.1} MiB ({:.0}%)",
            s.arena_used as f32 / MIB,
            s.arena_capacity as f32 / MIB,
            stats::percent(s.arena_used, s.arena_capacity)
        ),
    ];
    if !pipeline::engaged() {
        // v6.0: the arena pipeline only runs when the renderer draws its output (see `pipeline::engaged`).
        // Before the last line: that one is the arena gauge (hud.rs colours it).
        let at = lines.len().saturating_sub(1);
        lines.insert(at, "Standby: game draws its own meshes, 0 overhead".to_string());
    }
    if let Some(status) = guard::status() {
        lines.push(status.to_string());
        lines.push("Click any option or press F9 to try again".to_string());
    }
    lines
}

const MIB: f32 = 1024.0 * 1024.0;

// Rounded average of `n` packed light values (sky in the high nibble, block light in the low one); None when n == 0.
pub(crate) fn average_light(sky: u32, blk: u32, n: u32) -> Option<u8> {
    let s = (sky + n / 2).checked_div(n)?;
    let b = (blk + n / 2).checked_div(n)?;
    Some(((s as u8) << 4) | (b as u8))
}

// Colour of the GPU arena line on the F8 screen: green, yellow above 75 %, red above 90 % full.
pub fn arena_color() -> u32 {
    let s = stats::snapshot();
    let used = stats::percent(s.arena_used, s.arena_capacity);
    if used > 90.0 {
        0xFF5555
    } else if used > 75.0 {
        0xFFFF55
    } else {
        0x55FF55
    }
}

fn on_off(option: usize) -> &'static str {
    if config::enabled(option) { "ON" } else { "OFF" }
}

#[cfg(test)]
mod tests {

    #[test]
    fn breaker_trips_only_on_a_streak_of_slow_frames_while_loaded() {
        let b = guard::Breaker::new();
        for _ in 0..guard::SLOW_FRAMES_LIMIT * 3 {
            assert!(!b.observe(1000.0, false), "not blamed while nothing is loaded");
        }
        for _ in 0..guard::SLOW_FRAMES_LIMIT - 1 {
            assert!(!b.observe(1000.0, true));
        }
        assert!(!b.observe(16.0, true), "a good frame ends the streak");
        for _ in 0..guard::SLOW_FRAMES_LIMIT - 1 {
            assert!(!b.observe(1000.0, true));
        }
        assert!(b.observe(1000.0, true));
        assert_eq!(b.reason(), guard::Reason::SlowFrames);
        assert!(!b.observe(1000.0, true), "reports the trip once");
        b.reset();
        assert!(!b.tripped());
    }

    #[test]
    fn breaker_turns_a_panic_into_safe_mode() {
        let b = guard::Breaker::new();
        assert_eq!(b.run(|| 7), Some(7));
        let out: Option<()> = b.run(|| panic!("boom"));
        assert!(out.is_none());
        assert_eq!(b.reason(), guard::Reason::Panic);
        b.trip(guard::Reason::SlowFrames);
        assert_eq!(b.reason(), guard::Reason::Panic, "the first reason wins");
    }

    #[test]
    fn eviction_drops_far_sections_and_enforces_the_cap() {
        let items: Vec<([i32; 3], f64)> = (0..10).map(|i| ([i, 0, 0], (i * i) as f64)).collect();
        // limit 30: squares above 30 are 36, 49, 64, 81 -> x = 6..9
        let mut far = pipeline::evict_candidates(&items, 30.0, 100);
        far.sort();
        assert_eq!(far, vec![[6, 0, 0], [7, 0, 0], [8, 0, 0], [9, 0, 0]]);
        // cap 3 of the 6 that remain: the three farthest of them (x = 3, 4, 5) go too
        let mut capped = pipeline::evict_candidates(&items, 30.0, 3);
        capped.sort();
        assert_eq!(capped.len(), 7);
        assert!(!capped.contains(&[0, 0, 0]) && !capped.contains(&[1, 0, 0]) && !capped.contains(&[2, 0, 0]));
        assert!(pipeline::evict_candidates(&[], 1.0, 0).is_empty());
    }

    #[test]
    fn arena_memory_stays_bounded() {
        let reserved = gpu_arena::MAX_PAGES as u64 * (gpu_arena::VERTEX_PAGE_BYTES + gpu_arena::INDEX_PAGE_BYTES);
        assert!(reserved <= 256 << 20, "one arena may reserve at most 256 MiB, got {reserved}");
    }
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
        // Both blocks opaque: the shared plane at x = 7 / 8 is hidden, so only the outer shell is left
        // (-X: 1, +X: 1, and the two blocks' own top / bottom / front / back faces: 4 + 4).
        let mut p = props();
        p.set_opaque(3, true);
        let seq = greedy_mesh::mesh_section(&s, &Neighbors::default(), &p, None, true, Execution::Sequential);
        let par = greedy_mesh::mesh_section(&s, &Neighbors::default(), &p, None, true, Execution::Parallel);
        assert_eq!(seq.quads, par.quads);
        assert_eq!(seq.quad_count(), 10);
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
        assert_eq!(first.block, STONE);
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
    fn pipeline_is_idle_while_the_renderer_does_not_consume_it() {
        // v6.0: the mesher / render / tables hooks return at once, whatever the options say.
        assert!(!pipeline::RENDERER_CONSUMES_PLAN);
        if std::env::var_os("HOMIUM_EXPERIMENTAL_PIPELINE").is_none() {
            assert!(!pipeline::engaged());
        }
    }

    #[test]
    fn budgeted_flush_keeps_order_and_loses_nothing() {
        struct Recorder(Vec<(u64, usize)>, usize);
        impl gpu_arena::GpuBackend for Recorder {
            fn create_page(&mut self, _: gpu_arena::BufferKind, _: u32, _: u64) {
                self.1 += 1;
            }
            fn write(&mut self, _: gpu_arena::BufferKind, _: u32, offset: u64, data: &[u8]) {
                self.0.push((offset, data.len()));
            }
        }
        let mut arena = gpu_arena::Arena::new();
        let mesh = vertex_pack::pack_mesh(&greedy_mesh::mesh_section(
            &{
                let mut s = Section::empty();
                s.set(1, 1, 1, 1);
                s
            },
            &Neighbors::default(),
            &BlockProps::new(),
            None,
            true,
            Execution::Sequential,
        ));
        for _ in 0..50 {
            assert!(arena.alloc_mesh(&mesh).is_some());
        }
        let total = arena.queued_uploads();
        assert_eq!(total, 100);
        let mut rec = Recorder(Vec::new(), 0);
        let mut written = 0;
        let mut frames = 0;
        while arena.queued_uploads() > 0 {
            let n = arena.flush_budgeted(&mut rec, 1000);
            assert!(n >= 1, "every frame makes progress");
            assert!(n < total, "the budget spreads the uploads over several frames");
            written += n;
            frames += 1;
            assert!(frames < 1000);
        }
        assert_eq!(written, total);
        assert!(frames > 1);
        assert_eq!(rec.0.len(), total);
    }

    #[test]
    fn v3_options_defaults_and_buttons() {
        assert_eq!(config::TOGGLES.len(), 11);
        assert_eq!(config::TOGGLES[config::ADAPTIVE_LOD].0, "adaptive_lod");
        assert_eq!(config::TOGGLES[config::SPECIAL_BLOCKS].0, "special_blocks");
        assert_eq!(config::TOGGLES[config::SMOOTH_LIGHTING].0, "smooth_lighting");
        assert_eq!(config::TOGGLES[config::DISTANCE_LOD].0, "distance_lod");
        assert_eq!(config::TOGGLES[config::DRAW_BATCHING].0, "draw_batching");
        // toggles, then the LOD distance, the target FPS and the preset button.
        assert_eq!(settings_buttons().len(), config::TOGGLES.len() + 3);
        let buttons = settings_buttons();
        assert!(buttons[config::TOGGLES.len()].starts_with("LOD distance:"), "{buttons:?}");
        assert!(buttons[config::TOGGLES.len() + 1].starts_with("Target FPS"), "{buttons:?}");
        assert!(buttons[config::TOGGLES.len() + 2].starts_with("Preset:"), "{buttons:?}");
        assert_eq!(VERSION, "6.0.0");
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
        assert!(lines[3].starts_with("Sections culled: 1/1"), "{lines:?}");
        assert!(lines[4].starts_with("Faces hidden:"), "{lines:?}");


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

        // v4: tables -> mesher hook -> arena -> frame plan (global state, so it lives in this test too).
        config::set(config::SPECIAL_BLOCKS, true);
        pipeline::configure_tables(16, |id| pipeline::BlockTraits {
            opaque: id == STONE as u32,
            hides_same: id == GLASS as u32,
            shape: (id == WATER as u32)
                .then_some(special_blocks::Shape::Fluid { family: special_blocks::FAMILY_WATER, level: 0 }),
        });
        let snapshot = pipeline::SectionSnapshot::capture([0, 0, 0], None, |x, y, z| {
            let inside = (0..16).contains(&x) && (0..16).contains(&y) && (0..16).contains(&z);
            let id = if !inside {
                0
            } else if y < 4 {
                STONE as u32
            } else if y == 4 && x < 8 {
                WATER as u32
            } else {
                0
            };
            (id, 0xF0)
        });
        // Terrain (stone) and water (translucent special mesh) reach the arena.
        assert_eq!(pipeline::on_section_meshed(&snapshot, 0), 2);
        assert_eq!(pipeline::resident_sections(), 1);
        let mut rec = Recorder { pages: 0, writes: 0 };
        let frame = pipeline::begin_frame(1, [8.0, 8.0, 8.0], 8.0, |_| true, &mut rec);
        assert_eq!(frame.sections, 1);
        assert_eq!((frame.terrain_opaque.len(), frame.special_translucent.len()), (1, 1));
        assert!(frame.terrain_translucent.is_empty() && frame.special_opaque.is_empty());
        assert_eq!((rec.pages, rec.writes), (4, 4));
        assert_eq!(pipeline::command_count(&frame), 2);
        assert!(pipeline::latest().is_some_and(|p| p.frame == 1));
        on_frame(Duration::from_millis(8), |_| None);
        let lines = hud_lines(60.0);
        assert!(lines.iter().any(|l| l.starts_with("Special blocks: ON")), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("GPU arena:") && !l.contains("0.0/0.0")), "{lines:?}");
        // Special option OFF: water is meshed as a plain (translucent) cube by the terrain mesher.
        config::set(config::SPECIAL_BLOCKS, false);
        config::set(config::MESH_CACHING, false);
        let (reg, p2) = water_registry();
        let mut lone = Section::empty();
        lone.set(4, 4, 4, WATER);
        let lone_jobs = [greedy_mesh::MeshJob { pos: [3, 3, 3], section: &lone, neighbors: Neighbors::default(), light: None, version: Some(77), lod: 0 }];
        let off = engine::build_all(&lone_jobs, &p2, &reg);
        assert!(off[0].special.opaque.is_empty() && off[0].special.translucent.is_empty());
        assert_eq!(off[0].terrain.vertex_count(), 24);
        config::set(config::SPECIAL_BLOCKS, true);
        let on = engine::build_all(&lone_jobs, &p2, &reg);
        assert_eq!(on[0].terrain.vertex_count(), 0, "water left the cube mesh");
        assert_eq!(on[0].special.translucent.vertex_count(), 24);
        let all = [([3, 3, 3], on[0].clone())];
        let plan = engine::plan_draws_all([0.0; 3], &all, &p2);
        assert_eq!(plan.draw_calls, 1);
        assert_eq!(plan.special_translucent.commands.len(), 1);
        config::set(config::SPECIAL_BLOCKS, true);
        config::set(config::MESH_CACHING, true);
        // A block edit drops the meshes of that section and its neighbours.
        pipeline::on_block_changed([1, 1, 1]);
        assert_eq!(pipeline::resident_sections(), 0);

        // v5: presets, adaptive LOD, camera driven LOD (global options, so they live in this test too).
        config::set_lod_distance(12);
        for (i, preset) in presets::PRESETS.iter().enumerate() {
            let changes = presets::apply(i);
            assert_eq!(presets::current(), Some(i), "{}", preset.name);
            assert!(changes.iter().any(|(k, _)| *k == "lod_distance"), "{changes:?}");
            assert!(!changes.iter().any(|(k, _)| *k == "hud"), "a preset never touches the HUD option");
            assert!(config::enabled(config::HUD));
        }
        assert_eq!(mode_name(), "Vanilla", "the last preset switches everything off");
        assert!(config::enabled(config::HUD));
        presets::apply(1);
        assert_eq!(presets::label(), "Preset: Balanced");
        assert_eq!(mode_name(), "Greedy meshing");
        config::set(config::SMOOTH_LIGHTING, false);
        assert_eq!(presets::current_name(), "Custom");
        assert!(presets::cycle().len() > 5);
        assert_eq!(presets::current_name(), "Quality");
        assert_eq!(config::base_lod_distance(), 24);
        let button = config::TOGGLES.len() + 2;
        assert!(settings_buttons()[button].ends_with("Quality"));
        assert!(!click(button).is_empty());
        assert_eq!(presets::current_name(), "Balanced");
        assert_eq!(click(99), Vec::<(&str, &str)>::new());
        assert_eq!(click(config::DRAW_BATCHING), vec![("draw_batching", "false")]);
        assert_eq!(click(config::DRAW_BATCHING), vec![("draw_batching", "true")]);
        let fps = click(config::TOGGLES.len() + 1);
        assert_eq!(fps, vec![("target_fps", "75")]);
        assert_eq!(config::target_fps(), 75);
        config::set_target_fps(60);

        // The adaptive distance never exceeds the player's distance and only applies while the option is ON.
        presets::apply(1);
        config::set(config::ADAPTIVE_LOD, true);
        config::set_adaptive_lod_distance(6);
        assert_eq!(config::lod_distance(), 6);
        assert!(config::lod_label().contains("(now 6)"), "{}", config::lod_label());
        config::set_adaptive_lod_distance(40);
        assert_eq!(config::lod_distance(), 12);
        config::set_adaptive_lod_distance(8);
        config::set(config::ADAPTIVE_LOD, false);
        assert_eq!(config::lod_distance(), 12);
        // The camera decides the LOD of sections the mesher threads work on.
        pipeline::set_camera([8.0, 8.0, 8.0]);
        assert_eq!(pipeline::camera_section(), [0, 0, 0]);
        assert_eq!(pipeline::lod_for([0, 0, 0]), 0);
        assert!(pipeline::lod_for([30, 0, 0]) >= 2);
        pipeline::set_camera([-1.0, -17.0, 100.0]);
        assert_eq!(pipeline::camera_section(), [-1, -2, 6]);
        pipeline::set_camera([0.0; 3]);
        // The F9 key and the HUD show the preset.
        presets::apply(1);
        assert!(hud_lines(60.0)[0].starts_with("Horizon Rust Optimizer 6.0.0 [Balanced]"));
        assert!(hud_lines(60.0).iter().any(|l| l.starts_with("Adaptive LOD: OFF")));
        assert!(!cycle_preset().is_empty());
        assert_eq!(presets::current_name(), "Performance");
        assert!(hud_lines(60.0).iter().any(|l| l.starts_with("Adaptive LOD: ON | target 60 FPS")));
        presets::apply(1);
    }

    #[test]
    fn adaptive_rule_lowers_and_raises_with_hysteresis() {
        use adaptive::{decide, Decision};
        // 60 FPS target = 16.67 ms.
        assert_eq!(decide(16.0, 60, 12, 12), Decision::Keep);
        assert_eq!(decide(17.5, 60, 12, 12), Decision::Keep, "inside the 10 % band");
        assert_eq!(decide(25.0, 60, 12, 12), Decision::Lower(8));
        assert_eq!(decide(25.0, 60, 6, 12), Decision::Lower(4));
        assert_eq!(decide(25.0, 60, 4, 12), Decision::Keep, "already at the closest distance");
        assert_eq!(decide(5.0, 60, 8, 12), Decision::Raise(12));
        assert_eq!(decide(5.0, 60, 12, 12), Decision::Keep, "never above the player's distance");
        assert_eq!(decide(5.0, 60, 12, 14), Decision::Raise(14), "capped at the player's own value");
        assert_eq!(decide(13.0, 60, 8, 12), Decision::Keep, "between the two limits");
        assert_eq!(decide(f32::NAN, 60, 8, 12), Decision::Keep);
        assert_eq!(decide(0.0, 60, 8, 12), Decision::Keep);
        assert_eq!(decide(25.0, 0, 8, 12), Decision::Keep);
    }

    #[test]
    fn adaptive_controller_waits_between_changes() {
        use adaptive::{Controller, Decision, COOLDOWN, INTERVAL};
        let mut c = Controller::new();
        let mut current = 12u8;
        let mut changes = 0;
        // 4 seconds worth of terrible frames: one change per (COOLDOWN + 1) looks at most.
        for _ in 0..INTERVAL * 8 {
            if let Decision::Lower(v) = c.tick(40.0, 60, current, 12) {
                current = v;
                changes += 1;
            }
        }
        assert_eq!(changes, 2, "8 looks, a change needs 1 look + {COOLDOWN} cooldown looks: looks 1 and 5");
        assert_eq!(current, 6);
        // Nothing happens between two looks.
        let mut quiet = Controller::new();
        for _ in 0..INTERVAL - 1 {
            assert_eq!(quiet.tick(40.0, 60, 12, 12), Decision::Keep);
        }
        assert_eq!(quiet.tick(40.0, 60, 12, 12), Decision::Lower(8));
    }

    #[test]
    fn frame_log_reports_average_low_and_worst() {
        let mut log = frame_log::FrameLog::new();
        assert_eq!(log.summary(), frame_log::Summary::default());
        for _ in 0..99 {
            log.push(10.0);
        }
        log.push(50.0);
        let s = log.summary();
        assert_eq!(s.samples, 100);
        assert!((s.avg_ms - 10.4).abs() < 1e-3, "{s:?}");
        assert_eq!(s.max_ms, 50.0);
        assert_eq!(s.p99_ms, 10.0, "rank 99 of 100");
        assert!((s.avg_fps() - 96.15).abs() < 0.1);
        assert!((s.low_fps() - 100.0).abs() < 1e-3);
        // Garbage is ignored, huge hitches are capped, the ring forgets old frames.
        log.push(f32::NAN);
        log.push(-1.0);
        log.push(0.0);
        assert_eq!(log.summary().samples, 100);
        log.push(1.0e9);
        assert_eq!(log.summary().max_ms, 5000.0);
        for _ in 0..frame_log::CAPACITY {
            log.push(4.0);
        }
        let s = log.summary();
        assert_eq!((s.samples, s.avg_ms, s.max_ms), (frame_log::CAPACITY, 4.0, 4.0));
        log.clear();
        assert_eq!(log.summary().samples, 0);
    }

    #[test]
    fn option_values_are_parsed_forgivingly() {
        for yes in ["true", "TRUE", " True ", "1", "on", "Yes"] {
            assert_eq!(config::parse_bool(yes), Some(true), "{yes}");
        }
        for no in ["false", "False", "0", "off", " OFF", "no"] {
            assert_eq!(config::parse_bool(no), Some(false), "{no}");
        }
        for junk in ["", "maybe", "2", "tru"] {
            assert_eq!(config::parse_bool(junk), None, "{junk}");
        }
    }

    #[test]
    fn preset_tables_are_consistent() {
        for p in presets::PRESETS {
            assert!(config::LOD_CHOICES.iter().any(|&(v, _)| v == p.lod), "{} LOD {}", p.name, p.lod);
            assert_eq!(p.off & !presets::MASK, 0, "{} must not touch the HUD", p.name);
            if let Some(fps) = p.target_fps {
                assert!(config::FPS_CHOICES.iter().any(|&(v, _)| v == fps), "{} FPS {}", p.name, fps);
            }
        }
        // All presets are different from each other, otherwise the cycle gets stuck.
        for (i, a) in presets::PRESETS.iter().enumerate() {
            for b in &presets::PRESETS[i + 1..] {
                assert!(a.off != b.off || a.lod != b.lod, "{} == {}", a.name, b.name);
            }
        }
        assert_eq!(presets::MASK & (1 << config::HUD), 0);
    }

    // `every_version_string_agrees` (and the hook-wiring check) read the mixin sources with `include_str!`, which the
    // horizon-mixins support-module validator rejects (support modules must be self-contained). They live in
    // `tests/wiring.rs` (an integration test of the standalone crate) instead.
    #[test]
    fn key_table_is_well_formed() {
        for key in KEYS {
            assert!(!key[0].is_empty() && !key[1].is_empty() && key[2].starts_with("key.keyboard."), "{key:?}");
        }
    }

    // ----- v4 -----

    const WATER: BlockId = 10;
    const FENCE: BlockId = 11;
    const STAIRS: BlockId = 12;

    fn water_registry() -> (special_blocks::SpecialRegistry, BlockProps) {
        let mut reg = special_blocks::SpecialRegistry::new();
        reg.register(WATER, special_blocks::Shape::Fluid { family: special_blocks::FAMILY_WATER, level: 0 });
        reg.register(FENCE, special_blocks::Shape::Fence);
        reg.register(STAIRS, special_blocks::Shape::Stairs { facing: Face::PosX, top: false });
        reg.register(13, special_blocks::Shape::Cross);
        let mut p = props();
        reg.apply_to_props(&mut p);
        (reg, p)
    }

    fn special_mesh(s: &Section, p: &BlockProps, reg: &special_blocks::SpecialRegistry) -> draw_batcher::MaterialMesh {
        special_blocks::mesh_section(s, &Neighbors::default(), p, reg, None, true, false)
    }

    #[test]
    fn special_blocks_are_stripped_and_never_hide_faces() {
        let (reg, p) = water_registry();
        let mut s = Section::filled(STONE);
        s.set(5, 5, 5, WATER);
        let stripped = reg.strip(&s).expect("water is present");
        assert_eq!(stripped.get(5, 5, 5), AIR);
        assert!(reg.strip(&Section::filled(STONE)).is_none());
        // The six stones around the water now show their face towards it.
        let mask = compute_mask(&stripped, &Neighbors::default(), &p, Execution::Sequential);
        assert_eq!(mask.visible_faces, 6 * 256 + 6);
        assert!(!p.is_opaque(WATER) && !p.hides_same(WATER));
    }

    #[test]
    fn lone_water_block_has_six_faces_and_a_lowered_surface() {
        let (reg, p) = water_registry();
        let mut s = Section::empty();
        s.set(4, 4, 4, WATER);
        let mesh = special_mesh(&s, &p, &reg);
        assert!(mesh.opaque.is_empty());
        assert_eq!(mesh.translucent.vertex_count(), 6 * 4);
        let tops: Vec<_> = mesh
            .translucent
            .vertices
            .iter()
            .map(|&v| special_blocks::unpack(v))
            .filter(|v| v.face == Face::PosY as u8)
            .collect();
        assert_eq!(tops.len(), 4);
        // Source next to air: weighted average of the corner (vanilla), below the full 14/16.
        assert!(tops.iter().all(|v| v.pos[1] == 4 * 16 + 11), "{tops:?}");
    }

    #[test]
    fn water_under_water_has_no_top_and_neighbours_share_no_side() {
        let (reg, p) = water_registry();
        let mut s = Section::empty();
        s.set(4, 4, 4, WATER);
        s.set(4, 5, 4, WATER);
        s.set(5, 4, 4, WATER);
        let mesh = special_mesh(&s, &p, &reg);
        let faces = |face: Face| {
            mesh.translucent.vertices.iter().filter(|&&v| special_blocks::unpack(v).face == face as u8).count() / 4
        };
        // (4,4,4) is covered by water above, (5,4,4) and (4,5,4) show their tops; PosX of (4,4,4) is hidden.
        assert_eq!(faces(Face::PosY), 2);
        assert_eq!(faces(Face::PosX), 2);
    }

    #[test]
    fn plants_slabs_stairs_and_fences_make_their_own_geometry() {
        let (reg, p) = water_registry();
        let mut s = Section::empty();
        s.set(2, 2, 2, 13);
        let cross = special_mesh(&s, &p, &reg);
        assert!(cross.translucent.is_empty());
        assert_eq!(cross.opaque.vertex_count(), 16);

        let mut s = Section::empty();
        s.set(2, 2, 2, STAIRS);
        assert_eq!(special_mesh(&s, &p, &reg).opaque.vertex_count(), 14 * 4);

        let mut s = Section::empty();
        s.set(5, 5, 5, FENCE);
        assert_eq!(special_mesh(&s, &p, &reg).opaque.vertex_count(), 6 * 4);
        s.set(6, 5, 5, STONE);
        assert_eq!(special_mesh(&s, &p, &reg).opaque.vertex_count(), 6 * 4 + 8 * 4);
    }

    #[test]
    fn special_vertices_round_trip_and_names_classify() {
        let v = special_blocks::Vertex { pos: [256, 17, 3], face: 6, uv: [16, 9], light: 0xF3, block: 54321 };
        assert_eq!(special_blocks::unpack(special_blocks::pack(v)), v);
        use special_blocks::{classify, Shape};
        assert_eq!(classify("minecraft:water", &[("level", "3")]), Some(Shape::Fluid { family: 0, level: 3 }));
        assert_eq!(classify("minecraft:lava", &[("level", "9")]), Some(Shape::Fluid { family: 1, level: 8 }));
        assert_eq!(
            classify("minecraft:oak_stairs", &[("facing", "east"), ("half", "top")]),
            Some(Shape::Stairs { facing: Face::PosX, top: true })
        );
        assert_eq!(classify("minecraft:oak_slab", &[("type", "double")]), None);
        assert_eq!(classify("minecraft:oak_fence_gate", &[]), None);
        assert_eq!(classify("minecraft:dandelion", &[]), Some(Shape::Cross));
        assert_eq!(classify("minecraft:stone", &[]), None);
    }

    struct Recorder {
        pages: usize,
        writes: usize,
    }

    impl gpu_arena::GpuBackend for Recorder {
        fn create_page(&mut self, _: gpu_arena::BufferKind, _: u32, _: u64) {
            self.pages += 1;
        }

        fn write(&mut self, _: gpu_arena::BufferKind, _: u32, _: u64, data: &[u8]) {
            assert_eq!(data.len() % 4, 0);
            self.writes += 1;
        }
    }

    fn one_quad() -> vertex_pack::PackedMesh {
        vertex_pack::PackedMesh { vertices: vec![1, 2, 3, 4], indices: vertex_pack::Indices::U16(vec![0, 1, 2, 0, 2, 3]) }
    }

    #[test]
    fn arena_suballocates_reuses_after_the_frames_in_flight_and_flushes() {
        let mut arena = gpu_arena::Arena::with_page_sizes(1024, 1024);
        let mesh = one_quad();
        let a = arena.alloc_mesh(&mesh).expect("fits");
        let b = arena.alloc_mesh(&mesh).expect("fits");
        assert_eq!(a.vertices.page, b.vertices.page);
        assert_ne!(a.vertices.offset, b.vertices.offset);
        assert_eq!(arena.page_count(), 2);
        let mut rec = Recorder { pages: 0, writes: 0 };
        assert_eq!(arena.flush(&mut rec), 4);
        assert_eq!((rec.pages, rec.writes), (2, 4));
        assert_eq!(arena.flush(&mut rec), 0);

        arena.begin_frame(10);
        arena.free_mesh(a);
        let used = arena.used_bytes();
        arena.begin_frame(11);
        assert_eq!(arena.used_bytes(), used, "the GPU may still read it");
        arena.begin_frame(13);
        assert!(arena.used_bytes() < used);
        let c = arena.alloc_mesh(&mesh).expect("fits");
        assert_eq!(c.vertices.offset, a.vertices.offset, "the freed range is reused");
        assert!(arena.usage_percent() > 0.0);
    }

    #[test]
    fn arena_batches_group_by_page_pair_and_empty_meshes_are_skipped() {
        let mut arena = gpu_arena::Arena::with_page_sizes(64, 64);
        let mesh = one_quad();
        assert!(arena.alloc_mesh(&vertex_pack::PackedMesh::default()).is_none());
        let allocs: Vec<_> = (0..4).filter_map(|_| arena.alloc_mesh(&mesh)).collect();
        assert_eq!(allocs.len(), 4);
        // 32 bytes of vertices per mesh, 64-byte pages: two meshes per vertex page.
        assert_eq!(allocs[0].vertices.page, allocs[1].vertices.page);
        assert_ne!(allocs[1].vertices.page, allocs[2].vertices.page);
        let items: Vec<([f32; 3], gpu_arena::MeshAlloc)> =
            allocs.iter().enumerate().map(|(i, m)| ([i as f32, 0.0, 0.0], *m)).collect();
        let batches = gpu_arena::build_batches(&items);
        assert!(batches.len() >= 2);
        assert_eq!(batches.iter().map(|b| b.commands.len()).sum::<usize>(), 4);
        assert_eq!(batches[0].command_bytes().len(), batches[0].commands.len() * 20);
        assert_eq!(batches[0].commands[1].first_instance, 1);
    }
}

// Randomised invariants (v5): the meshers are compared with a naive reference on many random sections.
#[cfg(test)]
mod fuzz_tests {
    use super::face_cull::*;
    use super::greedy_mesh::{self, axes};
    use super::section::*;
    use std::collections::HashSet;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    // 1, 2 opaque; 3 translucent (shows its twins); 4 translucent (hides its twins).
    fn props() -> BlockProps {
        let mut p = BlockProps::with_opaque([1, 2]);
        p.set_cull_same(4, true);
        p
    }

    fn random_section(rng: &mut Rng, density: u64) -> Section {
        let mut s = Section::empty();
        for y in 0..SIZE {
            for z in 0..SIZE {
                for x in 0..SIZE {
                    if rng.below(100) < density {
                        s.set(x, y, z, 1 + rng.below(4) as BlockId);
                    }
                }
            }
        }
        s
    }

    // Terrain-like section: big flat areas, which is where greedy meshing actually merges.
    fn layered_section(rng: &mut Rng) -> Section {
        let mut s = Section::empty();
        for y in 0..SIZE {
            let id = if y < 4 { 1 } else if y < 8 { 1 + rng.below(4) as BlockId } else { 0 };
            for z in 0..SIZE {
                for x in 0..SIZE {
                    if id != 0 && rng.below(100) < 97 {
                        s.set(x, y, z, id);
                    }
                }
            }
        }
        s
    }

    fn reference_faces(s: &Section, nb: &Neighbors<'_>, props: &BlockProps) -> HashSet<(u8, usize, usize, usize)> {
        let mut out = HashSet::new();
        for y in 0..SIZE {
            for z in 0..SIZE {
                for x in 0..SIZE {
                    let id = s.get(x, y, z);
                    if id == AIR {
                        continue;
                    }
                    for face in Face::ALL {
                        let [dx, dy, dz] = face.offset();
                        let (nx, ny, nz) = (x as i32 + dx, y as i32 + dy, z as i32 + dz);
                        let inside = [nx, ny, nz].iter().all(|v| (0..SIZE as i32).contains(v));
                        let other = if inside {
                            Some(s.get(nx as usize, ny as usize, nz as usize))
                        } else {
                            nb.get(face).map(|o| {
                                o.get(nx.rem_euclid(16) as usize, ny.rem_euclid(16) as usize, nz.rem_euclid(16) as usize)
                            })
                        };
                        let hidden = other.is_some_and(|o| props.is_opaque(o) || (o == id && props.hides_same(id)));
                        if !hidden {
                            out.insert((face as u8, x, y, z));
                        }
                    }
                }
            }
        }
        out
    }

    fn quad_cells(q: &greedy_mesh::Quad) -> Vec<(u8, usize, usize, usize)> {
        let (n, u, v) = axes(q.face);
        let base = [q.x as usize, q.y as usize, q.z as usize];
        let mut cells = Vec::new();
        for i in 0..q.w as usize {
            for j in 0..q.h as usize {
                let mut c = base;
                c[u] += i;
                c[v] += j;
                debug_assert!(c[n] < SIZE);
                cells.push((q.face as u8, c[0], c[1], c[2]));
            }
        }
        cells
    }

    #[test]
    fn greedy_covers_exactly_the_visible_faces() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let props = props();
        let neighbor = random_section(&mut rng, 70);
        let solid = Section::filled(1);
        for case in 0..60 {
            let section = match case % 3 {
                0 => {
                    let d = 10 + rng.below(85);
                    random_section(&mut rng, d)
                }
                1 => layered_section(&mut rng),
                _ => random_section(&mut rng, 100),
            };
            let nb = match case % 4 {
                0 => Neighbors::default(),
                1 => Neighbors::default().with(Face::PosX, &neighbor).with(Face::NegY, &solid),
                2 => Neighbors::default().with(Face::PosZ, &solid).with(Face::NegZ, &neighbor).with(Face::PosY, &neighbor),
                _ => Neighbors::default().with(Face::NegX, &neighbor),
            };
            let want = reference_faces(&section, &nb, &props);
            let seq = greedy_mesh::mesh_section(&section, &nb, &props, None, true, Execution::Sequential);
            let par = greedy_mesh::mesh_section(&section, &nb, &props, None, true, Execution::Parallel);
            assert_eq!(seq.quads, par.quads, "case {case}: parallel differs from sequential");
            assert_eq!(seq.source_faces as usize, want.len(), "case {case}: face count");
            let mut seen = HashSet::new();
            for q in &seq.quads {
                assert!(q.w >= 1 && q.h >= 1 && q.w <= 16 && q.h <= 16, "case {case}: bad size {q:?}");
                for cell in quad_cells(q) {
                    assert!(seen.insert(cell), "case {case}: cell {cell:?} covered twice");
                    assert_eq!(section.get(cell.1, cell.2, cell.3), q.block, "case {case}: mixed blocks in {q:?}");
                }
            }
            assert_eq!(seen, want, "case {case}: quads do not cover exactly the visible faces");
            let mask = compute_mask(&section, &nb, &props, Execution::Parallel);
            assert_eq!(mask.visible_faces as usize, want.len());
        }
    }

    #[test]
    fn mesh_without_culling_covers_every_face() {
        let mut rng = Rng(42);
        let props = props();
        for _ in 0..10 {
            let section = random_section(&mut rng, 40);
            let blocks = section.blocks().iter().filter(|&&b| b != AIR).count();
            let mesh = greedy_mesh::mesh_section(&section, &Neighbors::default(), &props, None, false, Execution::Sequential);
            assert_eq!(mesh.source_faces as usize, blocks * 6);
            assert_eq!(mesh.quads.iter().map(|q| q.area() as usize).sum::<usize>(), blocks * 6);
        }
    }

    #[test]
    fn lod_meshes_stay_inside_the_section() {
        let mut rng = Rng(7);
        let props = props();
        for case in 0..30 {
            let section = if case % 2 == 0 { layered_section(&mut rng) } else { random_section(&mut rng, 60) };
            for level in 1..=super::lod_mesher::MAX_LEVEL {
                let mesh = super::lod_mesher::mesh_section(&section, &Neighbors::default(), &props, None, level);
                for q in &mesh.quads {
                    assert!(q.w >= 1 && q.h >= 1, "case {case} level {level}: empty quad {q:?}");
                    for c in q.corners() {
                        assert!(c.iter().all(|&v| v <= 16), "case {case} level {level}: corner outside {q:?}");
                    }
                    let packed = super::vertex_pack::pack_quad(q);
                    assert_eq!(packed.len(), 4);
                }
            }
        }
    }

    #[test]
    fn packed_meshes_have_valid_indices() {
        let mut rng = Rng(99);
        let props = props();
        for _ in 0..20 {
            let section = random_section(&mut rng, 50);
            let mesh = greedy_mesh::mesh_section(&section, &Neighbors::default(), &props, None, true, Execution::Sequential);
            let packed = super::vertex_pack::pack_mesh(&mesh);
            assert_eq!(packed.vertex_count() as usize, mesh.quads.len() * 4);
            assert_eq!(packed.index_count() as usize, mesh.quads.len() * 6);
            let bytes = packed.index_bytes();
            let stride = if packed.indices.is_u16() { 2 } else { 4 };
            assert_eq!(bytes.len(), packed.index_count() as usize * stride);
        }
    }

    #[test]
    fn arena_never_hands_out_overlapping_ranges() {
        use super::gpu_arena::{Allocation, Arena, MeshAlloc};
        let mut rng = Rng(2024);
        let props = props();
        let mut arena = Arena::with_page_sizes(1 << 16, 1 << 15);
        let mut live: Vec<MeshAlloc> = Vec::new();
        let overlaps = |a: &Allocation, b: &Allocation| a.page == b.page && a.offset < b.offset + b.size && b.offset < a.offset + a.size;
        for frame in 0..300u64 {
            arena.begin_frame(frame);
            for _ in 0..rng.below(4) {
                let density = 5 + rng.below(30);
                let section = random_section(&mut rng, density);
                let mesh = greedy_mesh::mesh_section(&section, &Neighbors::default(), &props, None, true, Execution::Sequential);
                let packed = super::vertex_pack::pack_mesh(&mesh);
                if let Some(alloc) = arena.alloc_mesh(&packed) {
                    assert_eq!(alloc.vertices.offset % 8, 0);
                    assert_eq!(alloc.indices.offset % 8, 0);
                    live.push(alloc);
                }
            }
            if !live.is_empty() && rng.below(3) != 0 {
                let i = rng.below(live.len() as u64) as usize;
                arena.free_mesh(live.swap_remove(i));
            }
            for i in 0..live.len() {
                for j in i + 1..live.len() {
                    assert!(!overlaps(&live[i].vertices, &live[j].vertices), "vertex ranges overlap at frame {frame}");
                    assert!(!overlaps(&live[i].indices, &live[j].indices), "index ranges overlap at frame {frame}");
                }
            }
            let _ = arena.take_uploads();
        }
    }
}
