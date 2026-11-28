#!/bin/sh
# One-time setup for the redesign's custom wires (type-coloured, glowing,
# animated perforations on the selection, drawn *under* the nodes).
#
# Copies egui_node_editor 0.10.0 from your Cargo cache into
# third_party/egui_node_editor, applies a small patch so the library hands
# its wire list to the app instead of drawing plain wires, and points the
# workspace at that copy. Safe to run again.
#
#   cd ~/dither_app/redesign_edition && sh scripts/setup_node_editor_fork.sh
set -e
cd "$(dirname "$0")/.."

SRC=$(ls -d "$HOME"/.cargo/registry/src/*/egui_node_editor-0.10.0 2>/dev/null | head -n 1)
if [ -z "$SRC" ]; then
  echo "egui_node_editor 0.10.0 isn't in your Cargo cache yet -- run 'cargo build --release' once, then this script."
  exit 1
fi

rm -rf third_party/egui_node_editor
mkdir -p third_party
cp -R "$SRC" third_party/egui_node_editor
chmod -R u+w third_party/egui_node_editor

python3 - third_party/egui_node_editor/src/editor_ui.rs <<'PY'
import sys
p = sys.argv[1]
s = open(p).read()
if "ene_wire_frame" in s:
    sys.exit(0)

# 1) Reserve a shape slot before the nodes are drawn, so wires go underneath.
marker = "/* Draw nodes */"
i = s.index(marker)
line_start = s.rfind("\n", 0, i) + 1
indent = s[line_start:i]
s = s[:line_start] + indent + "let wire_slot = ui.painter().add(Shape::Noop);\n" + s[line_start:]

# 2) Collect finished connections instead of drawing them.
loop = "for (input, output) in self.graph.iter_connections()"
i = s.index(loop)
line_start = s.rfind("\n", 0, i) + 1
indent = s[line_start:i]
body_open = s.index("{", i)
depth = 0
for k in range(body_open, len(s)):
    if s[k] == "{":
        depth += 1
    elif s[k] == "}":
        depth -= 1
        if depth == 0:
            body_close = k
            break
body = s[body_open:body_close + 1]
d0 = body.index("draw_connection(")
d1 = body.index(");", d0) + 2
body = body[:d0] + "wires.push((src_pos, dst_pos, connection_color, input, output));" + body[d1:]
after = (
    "\n" + indent + "// Patched for the dither app: hand the wires over; the app paints\n"
    + indent + "// them into `wire_slot` (under the nodes).\n"
    + indent + "{\n"
    + indent + "    let frame = (ui.layer_id(), wire_slot, ui.clip_rect(), self.pan_zoom.zoom, std::sync::Arc::new(wires));\n"
    + indent + "    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new(\"ene_wire_frame\"), frame));\n"
    + indent + "    let rects = std::sync::Arc::new(node_rects.clone());\n"
    + indent + "    ui.ctx().data_mut(|d| d.insert_temp(egui::Id::new(\"ene_node_rects\"), rects));\n"
    + indent + "}"
)
s = (s[:line_start]
     + indent + "let mut wires: Vec<(Pos2, Pos2, Color32, InputId, OutputId)> = Vec::new();\n"
     + s[line_start:body_open] + body + after + s[body_close + 1:])
open(p, "w").write(s)
print("Patched", p)
PY

if ! grep -q 'third_party/egui_node_editor' Cargo.toml; then
  printf '\n[patch.crates-io]\negui_node_editor = { path = "third_party/egui_node_editor" }\n' >> Cargo.toml
  echo "Pointed Cargo.toml at third_party/egui_node_editor"
fi
echo "Done. Now: cargo build --release"
