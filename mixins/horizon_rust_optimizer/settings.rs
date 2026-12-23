// The mod's settings page (Options > Mods): one ON/OFF button per option of config::TOGGLES, plus the Distance LOD distance button.
fn horizon_rust_optimizer_settings(game: &mut crate::game::Game<'_>, mod_id: &str, buttons: &mut Vec<String>) {
    use crate::game::horizon_rust_optimizer as m;
    if mod_id != m::ID {
        return;
    }
    m::config::sync(|k| game.native_setting(m::ID, k));
    buttons.extend(m::settings_buttons());
}
