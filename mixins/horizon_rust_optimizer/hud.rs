// The statistics box on F8 (F1 hides it like the rest of the HUD): v4 adds the Special blocks line and the GPU arena gauge.
fn horizon_rust_optimizer_hud(
    game: &mut crate::game::Game<'_>,
    batch: &mut horizon_client::hud::HudBatch,
    corners: &mut horizon_client::extras_hud::Corners,
) {
    use crate::game::horizon_rust_optimizer as m;
    use horizon_client::extras::Corner;
    if !game.native_on(m::ID) {
        return;
    }
    m::config::sync(|k| game.native_setting(m::ID, k));
    // F3's debug screen takes the top corners.
    let corner = Corner::BottomRight;
    if !m::config::enabled(m::config::HUD) || !game.native_corner_shown(corner) {
        return;
    }
    let lines = m::hud_lines(game.native_frame_rate().0 as f32);
    let w = lines.iter().map(|l| game.native_text_width(l)).fold(0.0, f32::max) + 4.0;
    let h = 10.0 * lines.len() as f32 + 2.0;
    let (x, y) = corners.place(corner, w, h);
    game.native_fill(batch, [x, y, w, h], 0x80000000);
    // The last line is the GPU arena gauge (green / yellow / red by how full the arena pages are).
    let last = lines.len().saturating_sub(1);
    for (i, line) in lines.iter().enumerate() {
        let color = if i == last { m::arena_color() } else { 0xFFFFFF };
        game.native_text(batch, line, [x + 2.0, y + 2.0 + 10.0 * i as f32], color, true);
    }
}
