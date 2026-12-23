// Render loop hook: runs once per frame, before Horizon's own native_frame body.
fn horizon_rust_optimizer_frame(game: &mut crate::game::Game<'_>, elapsed: std::time::Duration) {
    use crate::game::horizon_rust_optimizer as m;
    // Turned off in Options > Mods: nothing runs (the mesher / render hooks check `pipeline::active`).
    let on = game.native_on(m::ID);
    m::pipeline::set_active(on);
    if !on {
        return;
    }
    m::guard::run(|| m::on_frame(elapsed, |k| game.native_setting(m::ID, k)));
}
