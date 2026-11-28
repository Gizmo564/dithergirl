# third_party/egui_node_editor

A copy of [egui_node_editor](https://crates.io/crates/egui_node_editor) 0.10.0 (MIT licensed,
see its `Cargo.toml` for authors), patched by `scripts/setup_node_editor_fork.sh` so the app can
draw its own wires. The only change is in `src/editor_ui.rs` (search for `ene_wire_frame`).
