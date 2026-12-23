// A click on the settings page: flips (or cycles) that option and keeps it.
fn horizon_rust_optimizer_click(game: &mut crate::game::Game<'_>, mod_id: &str, button: usize) {
    use crate::game::horizon_rust_optimizer as m;
    if mod_id != m::ID {
        return;
    }
    m::config::sync(|k| game.native_setting(m::ID, k));
    // Toggles flip ON/OFF; the last button cycles the Distance LOD distance (chunks).
    if let Some((key, value)) = m::flip_any(button) {
        game.native_set_setting(m::ID, key, value);
    }
}
