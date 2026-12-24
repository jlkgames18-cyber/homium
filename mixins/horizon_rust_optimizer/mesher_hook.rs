// Mesher hook (HEAD of `Mesher::mesh`, runs on Horizon's meshing worker threads): hands the section that is about to be
// meshed to the optimizer pipeline (cull + greedy + special blocks -> GPU arena). Horizon's own mesh is not touched.
//
// v5.1: was a RETURN hook receiving the finished `SectionMesh`, which horizon-mixins cannot apply to `Mesher::mesh`
// (closures in the body). The only thing the hook needed from the mesh was "is anything drawn at all"; that is now read
// from the section itself (an all-air section draws nothing). A buried section simply produces empty optimizer meshes.
//
// v6.0: idle unless the renderer consumes the plan (`pipeline::engaged`).
//
// v5.2: nothing consumes the arena while Draw batching is OFF, so the hook does nothing then (building meshes anyway
// queued uploads that were never flushed: a memory leak). The whole body runs under the circuit breaker: a panic
// switches the optimizer off instead of killing the mesher thread.
fn horizon_rust_optimizer_mesh(region: &[[Option<&crate::chunk::Chunk>; 3]; 3], sy: i32) {
    use crate::horizon_rust_optimizer as m;
    // v6.0: one atomic load. Horizon does not draw the optimizer's meshes yet, so meshing every section twice
    // (capture 18^3 blocks, cull, greedy, pack, arena) was pure overhead on the worker threads: see `pipeline::engaged`.
    if !m::pipeline::engaged() || !m::config::enabled(m::config::DRAW_BATCHING) {
        return;
    }
    m::guard::run(|| {
        let Some(center) = region[1][1] else {
            return;
        };
        let base_y = center.min_y() + sy * 16;
        let pos = [center.x, base_y.div_euclid(16), center.z];
        // Nothing drawn: the section has no resident optimizer mesh either.
        if center.sections.get(sy as usize).is_none_or(|section| section.is_uniform(0)) {
            m::pipeline::on_section_unloaded(pos);
            return;
        }
        // Section-local x, y, z in -1..=16 -> (block state id, light) from the 3 x 3 chunks around the column.
        let sample = |x: i32, y: i32, z: i32| -> (u32, u8) {
            match region[((z + 16) >> 4) as usize][((x + 16) >> 4) as usize] {
                Some(chunk) => (chunk.get(x & 15, base_y + y, z & 15), chunk.light(x & 15, base_y + y, z & 15)),
                None => (0, 0xF0),
            }
        };
        let snapshot = m::pipeline::SectionSnapshot::capture(pos, None, sample);
        m::pipeline::on_section_meshed(&snapshot, m::pipeline::lod_for(pos));
    });
}
