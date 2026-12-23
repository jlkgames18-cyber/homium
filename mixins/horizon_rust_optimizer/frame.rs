// Render loop hook: runs once per frame, before Horizon's own native_frame body.
fn horizon_rust_optimizer_frame(game: &mut crate::game::Game<'_>, elapsed: std::time::Duration) {
    use crate::game::horizon_rust_optimizer as m;
    // Turned off in Options > Mods: nothing runs.
    if !game.native_on(m::ID) {
        return;
    }
    m::on_frame(elapsed, |k| game.native_setting(m::ID, k));
}
