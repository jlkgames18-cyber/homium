// The mod's key (KEYS in runtime.rs): the player picks it in Options > Mods.
fn horizon_rust_optimizer_key(game: &mut crate::game::Game<'_>, key: &str, pressed: bool) {
    use crate::game::horizon_rust_optimizer as m;
    if !pressed || !game.native_on(m::ID) || !game.native_playing() {
        return;
    }
    for [name, _, default] in m::KEYS {
        if key != game.native_mod_key(m::ID, name, default) {
            continue;
        }
        m::config::sync(|k| game.native_setting(m::ID, k));
        if *name == "toggle_hud" {
            if let Some((setting, on)) = m::flip(m::config::HUD) {
                game.native_set_setting(m::ID, setting, m::config::stored(on));
            }
        } else if *name == "cycle_preset" {
            for (setting, value) in m::cycle_preset() {
                game.native_set_setting(m::ID, setting, value);
            }
        }
    }
}
