// The mod's row in Options > Mods, and its keys (name, label, default key).
fn horizon_rust_optimizer_listed(mods: &mut Vec<crate::game::native_hooks::NativeMod>) {
    use crate::game::horizon_rust_optimizer as m;
    mods.push(crate::game::native_hooks::NativeMod {
        id: m::ID.into(),
        title: format!("{} {}", m::NAME, m::VERSION),
        description: m::DESCRIPTION.into(),
        keys: m::KEYS
            .iter()
            .map(|[n, l, d]| [n.to_string(), l.to_string(), d.to_string()])
            .collect(),
    });
}
