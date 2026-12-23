// A click on the settings page: flips that option and keeps it.
fn horizon_rust_optimizer_click(game: &mut crate::game::Game<'_>, mod_id: &str, button: usize) {
    use crate::game::horizon_rust_optimizer as m;
    if mod_id != m::ID {
        return;
    }
    m::config::sync(|k| game.native_setting(m::ID, k));
    if let Some((key, on)) = m::flip(button) {
        game.native_set_setting(m::ID, key, m::config::stored(on));
    }
}
