// Block hook (HEAD of `Game::set_block`): a block was broken, placed or changed by the server; the optimizer drops the
// stale meshes of that section and its neighbours (Horizon queues the re-meshing itself, which then refills them).
fn horizon_rust_optimizer_block(game: &mut crate::game::Game<'_>, pos: [i32; 3]) {
    use crate::game::horizon_rust_optimizer as m;
    if !game.native_on(m::ID) {
        return;
    }
    m::guard::run(|| m::pipeline::on_block_changed(pos));
}
