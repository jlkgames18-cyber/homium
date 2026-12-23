// Tables hook (RETURN of `MeshTables::new`): feeds the optimizer with Horizon's block facts: which states are opaque,
// which hide their twin (glass, leaves, ice) and which are fluid blocks (water / lava with their level).
// Fluids are only the fluid BLOCKS themselves (no model); waterlogged blocks keep their model and stay normal blocks.
fn horizon_rust_optimizer_tables(tables: crate::Result<crate::mesher::MeshTables>) -> crate::Result<crate::mesher::MeshTables> {
    use crate::horizon_rust_optimizer as m;
    if let Ok(t) = &tables {
        m::pipeline::configure_tables(t.info.len(), |id| {
            let info = &t.info[id as usize];
            let shape = match info.fluid.kind() {
                FluidKind::Empty => None,
                _ if info.model || info.solid => None,
                kind => {
                    let lava = matches!(kind, FluidKind::Lava | FluidKind::FlowingLava);
                    let level = if info.fluid.falling() { 8 } else { 8u8.saturating_sub(info.fluid.amount().clamp(1, 8)) };
                    let family = if lava { m::special_blocks::FAMILY_LAVA } else { m::special_blocks::FAMILY_WATER };
                    Some(m::special_blocks::Shape::Fluid { family, level })
                }
            };
            m::pipeline::BlockTraits { opaque: info.solid, hides_same: info.overlay, shape }
        });
    }
    tables
}
