// Tables hook (HEAD of `Mesher::mesh`): feeds the optimizer with Horizon's block facts: which states are opaque,
// which hide their twin (glass, leaves, ice) and which are fluid blocks (water / lava with their level).
// Fluids are only the fluid BLOCKS themselves (no model); waterlogged blocks keep their model and stay normal blocks.
//
// v5.1: this used to be a RETURN hook on `MeshTables::new`, but horizon-mixins cannot rewrite the returns of a
// function that contains closures and `?` (E_UNSUPPORTED_CONTROL_FLOW). HEAD supports such bodies, so the tables are
// configured lazily instead: once per `MeshTables` instance (a resource-pack reload builds a new one and reconfigures).
fn horizon_rust_optimizer_tables(mesher: &crate::mesher::Mesher<'_>) {
    use crate::horizon_rust_optimizer as m;
    use std::sync::Mutex;

    // v6.0: the tables only feed the optimizer pipeline; while it is idle this hook costs nothing (no global lock on
    // every `Mesher::mesh` call of every worker thread).
    if !m::pipeline::engaged() {
        return;
    }

    static CONFIGURED: Mutex<(usize, usize)> = Mutex::new((0, 0));

    let t = mesher.tables;
    let key = (t as *const crate::mesher::MeshTables as usize, t.info.len());
    // Held while configuring, so a second mesher thread never meshes with half-built tables.
    let mut done = CONFIGURED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if *done == key {
        return;
    }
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
    *done = key;
}
