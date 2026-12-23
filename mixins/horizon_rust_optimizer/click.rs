// A click on the settings page: flips (or cycles) that option and keeps it. The preset button changes several at once.
fn horizon_rust_optimizer_click(game: &mut crate::game::Game<'_>, mod_id: &str, button: usize) {
    use crate::game::horizon_rust_optimizer as m;
    if mod_id != m::ID {
        return;
    }
    m::config::sync(|k| game.native_setting(m::ID, k));
    // Toggles flip ON/OFF; then come the Distance LOD distance, the target FPS and the preset buttons.
    for (key, value) in m::click(button) {
        game.native_set_setting(m::ID, key, value);
    }
}
