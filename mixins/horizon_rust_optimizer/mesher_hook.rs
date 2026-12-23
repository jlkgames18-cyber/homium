// Mesher hook (RETURN of `Mesher::mesh`, runs on Horizon's meshing worker threads): hands the section that was
// just meshed to the optimizer pipeline (cull + greedy + special blocks -> GPU arena). Horizon's own mesh is returned unchanged.
fn horizon_rust_optimizer_mesh(
    mesh: crate::mesher::SectionMesh,
    region: &[[Option<&crate::chunk::Chunk>; 3]; 3],
    sy: i32,
) -> crate::mesher::SectionMesh {
    use crate::horizon_rust_optimizer as m;
    if !m::pipeline::active() {
        return mesh;
    }
    let Some(center) = region[1][1] else {
        return mesh;
    };
    let base_y = center.min_y() + sy * 16;
    let pos = [center.x, base_y.div_euclid(16), center.z];
    // Nothing drawn: the section has no resident optimizer mesh either.
    if mesh.solid.is_empty() && mesh.translucent.is_empty() {
        m::pipeline::on_section_unloaded(pos);
        return mesh;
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
    mesh
}
