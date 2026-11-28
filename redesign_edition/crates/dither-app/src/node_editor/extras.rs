//! Right-click menus (nodes and frames), node presets and the library's
//! Custom section, frames/comments, A/B snapshots, the render queue and
//! autosaved images.

use std::path::{Path, PathBuf};

use super::*;

/// One queued render: the graph as it was when queued, where to write it,
/// and whether it's the still's animation (else the loaded video).
pub(super) struct QueueItem {
    pub label: String,
    pub snapshot: String,
    pub output: PathBuf,
    pub animation: bool,
}

/// A saved preset (single node) or group, shown in the Custom section.
#[derive(Clone)]
pub(super) struct CustomItem {
    pub name: String,
    pub path: PathBuf,
    /// `Some` for a node preset, `None` for a group.
    pub template: Option<EditorNodeTemplate>,
}

pub(super) fn presets_dir() -> PathBuf {
    user_templates_dir().join("presets")
}

pub(super) fn groups_dir() -> PathBuf {
    user_templates_dir().join("groups")
}

const FRAME_COLORS: [[u8; 3]; 6] = [[61, 123, 255], [255, 122, 47], [182, 242, 58], [138, 92, 255], [255, 63, 164], [47, 214, 232]];

/// What a node's right-click menu asked for.
enum NodeAct {
    SavePreset,
    LoadPreset(PathBuf),
    Reset,
    ToggleMask,
    ApplyTo(u8),
    ToggleBypass,
    ToggleCollapse,
    Preview,
    Compare,
    ToggleDrivers,
    Randomise,
    LockSeeds,
    Duplicate,
    Delete,
    Explain,
    Frame,
}

fn node_rects(ctx: &egui::Context) -> Option<std::sync::Arc<HashMap<ene::NodeId, egui::Rect>>> {
    ctx.data(|d| d.get_temp::<std::sync::Arc<HashMap<ene::NodeId, egui::Rect>>>(egui::Id::new("ene_node_rects")))
}

/// A popup at `pos`; returns whether it should stay open.
fn popup(ctx: &egui::Context, id: &str, pos: egui::Pos2, add: impl FnOnce(&mut egui::Ui)) -> bool {
    let area = egui::Area::new(egui::Id::new(id)).fixed_pos(pos).order(egui::Order::Foreground).show(ctx, |ui| {
        egui::Frame::popup(ui.style()).show(ui, |ui| {
            ui.set_min_width(210.0);
            add(ui);
        });
    });
    let pointer = ctx.input(|i| i.pointer.interact_pos());
    let outside = ctx.input(|i| i.pointer.any_pressed()) && pointer.is_some_and(|p| !area.response.rect.contains(p));
    !(outside || ctx.input(|i| i.key_pressed(egui::Key::Escape)))
}

impl NodeEditorScreen {
    // ------------------------------------------------------------------
    // Effect mask input on/off
    // ------------------------------------------------------------------

    pub(super) fn set_effect_mask(&mut self, id: ene::NodeId, on: bool) {
        let Some(node) = self.state.graph.nodes.get(id) else { return };
        if !node.user_data.template.has_effect_mask() {
            return;
        }
        let existing = node.get_input(EFFECT_MASK_PORT).ok();
        match (on, existing) {
            (true, None) => {
                self.state.graph.add_input_param(
                    id,
                    EFFECT_MASK_PORT.to_owned(),
                    EditorDataType::Mask,
                    EditorValueType::Image,
                    ene::InputParamKind::ConnectionOnly,
                    true,
                );
            }
            (false, Some(input)) => self.state.graph.remove_input_param(input),
            _ => {}
        }
        if let Some(n) = self.state.graph.nodes.get_mut(id) {
            n.user_data.effect_mask_on = on;
        }
    }

    // ------------------------------------------------------------------
    // Right-click
    // ------------------------------------------------------------------

    /// Right-click on the canvas: a node, a frame, or empty space.
    pub(super) fn canvas_right_click(&mut self, ctx: &egui::Context, editor_rect: egui::Rect) {
        let Some(p) = ctx.input(|i| i.pointer.interact_pos()) else { return };
        if !editor_rect.contains(p) {
            return;
        }
        self.add_menu = None;
        self.node_menu = None;
        self.frame_menu = None;
        let rects = node_rects(ctx);
        if let Some(rects) = &rects {
            if let Some((&id, _)) = rects.iter().find(|(_, r)| r.contains(p)) {
                if !self.state.selected_nodes.contains(&id) {
                    self.state.selected_nodes = vec![id];
                }
                self.node_menu = Some((p, id));
                return;
            }
            if let Some(i) = self.frame_rects(rects).into_iter().rev().find(|(_, r, _)| r.contains(p)).map(|f| f.0) {
                self.frame_menu = Some((p, i));
                return;
            }
        }
        let graph_pos = p - self.state.pan_zoom.pan - editor_rect.min.to_vec2();
        self.add_menu = Some((p, graph_pos));
        self.add_menu_search.clear();
    }

    pub(super) fn node_context_menu(&mut self, ctx: &egui::Context) {
        let Some((pos, id)) = self.node_menu else { return };
        let Some(node) = self.state.graph.nodes.get(id) else {
            self.node_menu = None;
            return;
        };
        let d = &node.user_data;
        let t = d.template;
        let seeds = seed_fields(t);
        let seeds_locked = !seeds.is_empty() && seeds.iter().all(|f| d.rand_locks.iter().any(|l| l == f));
        let (mask_on, bypassed, collapsed, drivers_on, apply_to) = (d.effect_mask_on, d.bypassed, d.collapsed, d.show_drivers, d.apply_to);
        let presets: Vec<CustomItem> = self.custom_items().into_iter().filter(|c| c.template == Some(t)).collect();
        let mut act: Option<NodeAct> = None;
        let keep = popup(ctx, "node_context_menu", pos, |ui| {
            ui.label(egui::RichText::new(t.label()).strong());
            ui.separator();
            if ui.button("Save preset...").clicked() {
                act = Some(NodeAct::SavePreset);
            }
            ui.menu_button(format!("Load preset ({})", presets.len()), |ui| {
                if presets.is_empty() {
                    ui.label(egui::RichText::new("No presets for this node yet").weak());
                }
                for p in &presets {
                    if ui.button(&p.name).clicked() {
                        act = Some(NodeAct::LoadPreset(p.path.clone()));
                    }
                }
            });
            if ui.button("Reset to defaults").clicked() {
                act = Some(NodeAct::Reset);
            }
            if t.has_effect_mask() {
                ui.separator();
                let label = if mask_on { "Remove effect mask" } else { "Add effect mask" };
                if ui.button(label).on_hover_text("An input for a Mask: the effect only shows where the mask is white.").clicked() {
                    act = Some(NodeAct::ToggleMask);
                }
                ui.menu_button("Apply to", |ui| {
                    for (i, name) in dither_core::dither::fx_extra::APPLY_TO.iter().enumerate() {
                        if ui.selectable_label(apply_to as usize == i, *name).clicked() {
                            act = Some(NodeAct::ApplyTo(i as u8));
                        }
                    }
                });
            }
            ui.separator();
            if t.is_bypassable() && ui.button(if bypassed { "Turn bypass off" } else { "Bypass (skip this node)" }).clicked() {
                act = Some(NodeAct::ToggleBypass);
            }
            if ui.button(if collapsed { "Expand settings" } else { "Collapse settings" }).clicked() {
                act = Some(NodeAct::ToggleCollapse);
            }
            if t.ports().1.first() == Some(&"image") {
                if ui.add(egui::Button::new("Preview this node").shortcut_text("P")).clicked() {
                    act = Some(NodeAct::Preview);
                }
                if ui.add(egui::Button::new("Compare (wipe)").shortcut_text("Shift+P")).clicked() {
                    act = Some(NodeAct::Compare);
                }
            }
            if !t.driver_fields().is_empty() {
                ui.separator();
                if ui.button(if drivers_on { "Hide animate / randomise" } else { "Animate & randomise..." }).clicked() {
                    act = Some(NodeAct::ToggleDrivers);
                }
                if ui.add(egui::Button::new("Randomise settings").shortcut_text("Shift+R")).clicked() {
                    act = Some(NodeAct::Randomise);
                }
                let mut locked = seeds_locked;
                if !seeds.is_empty() && ui.checkbox(&mut locked, "Lock seed").clicked() {
                    act = Some(NodeAct::LockSeeds);
                }
            }
            ui.separator();
            if ui.button("Put in a frame").clicked() {
                act = Some(NodeAct::Frame);
            }
            if ui.add(egui::Button::new("Duplicate").shortcut_text("Cmd+D")).clicked() {
                act = Some(NodeAct::Duplicate);
            }
            if ui.add(egui::Button::new("Delete").shortcut_text("Delete")).clicked() {
                act = Some(NodeAct::Delete);
            }
            if ui.button("Explain this node").clicked() {
                act = Some(NodeAct::Explain);
            }
        });
        if !keep || act.is_some() {
            self.node_menu = None;
        }
        if let Some(a) = act {
            self.run_node_act(ctx, id, a);
        }
    }

    fn run_node_act(&mut self, ctx: &egui::Context, id: ene::NodeId, act: NodeAct) {
        let mut reeval = true;
        match act {
            NodeAct::SavePreset => {
                self.save_preset(id);
                reeval = false;
            }
            NodeAct::LoadPreset(path) => match read_preset(&path) {
                Ok((_, node)) => self.replace_node_settings(ctx, id, node),
                Err(e) => self.status = format!("Couldn't read preset: {e}"),
            },
            NodeAct::Reset => {
                let Some(t) = self.state.graph.nodes.get(id).map(|n| n.user_data.template) else { return };
                let def = self.default_project_node_value(t);
                self.replace_node_settings(ctx, id, def);
            }
            NodeAct::ToggleMask => {
                let on = self.state.graph.nodes.get(id).is_some_and(|n| n.user_data.effect_mask_on);
                self.set_effect_mask(id, !on);
                self.status = if on { "Effect mask removed.".into() } else { "Effect mask added: wire a Mask into it.".into() };
            }
            NodeAct::ApplyTo(m) => {
                if let Some(n) = self.state.graph.nodes.get_mut(id) {
                    n.user_data.apply_to = m;
                }
            }
            NodeAct::ToggleBypass => {
                if let Some(n) = self.state.graph.nodes.get_mut(id) {
                    n.user_data.bypassed = !n.user_data.bypassed;
                }
            }
            NodeAct::ToggleCollapse => {
                if let Some(n) = self.state.graph.nodes.get_mut(id) {
                    n.user_data.collapsed = !n.user_data.collapsed;
                }
                reeval = false;
            }
            NodeAct::Preview => {
                self.state.selected_nodes = vec![id];
                self.run_cmd(ctx, shell::Cmd::PreviewSelected);
                reeval = false;
            }
            NodeAct::Compare => {
                self.state.selected_nodes = vec![id];
                self.run_cmd(ctx, shell::Cmd::CompareSelected);
                reeval = false;
            }
            NodeAct::ToggleDrivers => {
                if let Some(n) = self.state.graph.nodes.get_mut(id) {
                    n.user_data.show_drivers = !n.user_data.show_drivers;
                }
                reeval = false;
            }
            NodeAct::Randomise => self.randomise_node(id),
            NodeAct::LockSeeds => {
                if let Some(n) = self.state.graph.nodes.get_mut(id) {
                    let fields = seed_fields(n.user_data.template);
                    let locks = &mut n.user_data.rand_locks;
                    if fields.iter().all(|f| locks.iter().any(|l| l == f)) {
                        locks.retain(|l| !fields.iter().any(|f| f == l));
                    } else {
                        for f in fields {
                            if !locks.iter().any(|l| l == f) {
                                locks.push(f.to_owned());
                            }
                        }
                    }
                }
                reeval = false;
            }
            NodeAct::Duplicate => {
                self.state.selected_nodes = vec![id];
                self.duplicate_selected(ctx);
                reeval = false;
            }
            NodeAct::Delete => {
                self.state.selected_nodes = vec![id];
                self.delete_selected(ctx);
                reeval = false;
            }
            NodeAct::Explain => {
                self.state.selected_nodes = vec![id];
                self.explain_selected();
                reeval = false;
            }
            NodeAct::Frame => {
                let mut members: Vec<u64> = self
                    .selected_existing()
                    .into_iter()
                    .filter_map(|n| self.state.graph.nodes.get(n).map(|n| n.user_data.uid))
                    .collect();
                if let Some(uid) = self.state.graph.nodes.get(id).map(|n| n.user_data.uid) {
                    if !members.contains(&uid) {
                        members = vec![uid];
                    }
                }
                let n = self.frames.len();
                self.frames.push(FrameBox { title: format!("Frame {}", n + 1), color: FRAME_COLORS[n % FRAME_COLORS.len()], members });
                self.status = "Framed. Right-click the frame's title to rename or recolour it.".to_owned();
                reeval = false;
            }
        }
        self.history_dirty = true;
        if reeval {
            self.reevaluate(ctx);
        }
    }

    // ------------------------------------------------------------------
    // Frames
    // ------------------------------------------------------------------

    /// (frame index, whole rect, title bar rect) for frames with visible nodes.
    pub(super) fn frame_rects(&self, rects: &HashMap<ene::NodeId, egui::Rect>) -> Vec<(usize, egui::Rect, egui::Rect)> {
        let by_uid: HashMap<u64, ene::NodeId> = self.state.graph.nodes.iter().map(|(id, n)| (n.user_data.uid, id)).collect();
        let mut out = Vec::new();
        for (i, f) in self.frames.iter().enumerate() {
            let mut r = egui::Rect::NOTHING;
            for uid in &f.members {
                if let Some(nr) = by_uid.get(uid).and_then(|id| rects.get(id)) {
                    r = r.union(*nr);
                }
            }
            if !r.is_positive() {
                continue;
            }
            let body = r.expand(14.0);
            let title = egui::Rect::from_min_max(egui::pos2(body.left(), body.top() - 24.0), egui::pos2(body.right(), body.top()));
            out.push((i, body.union(title), title));
        }
        out
    }

    /// Frame boxes (drawn under the nodes) and their titles (on top).
    pub(super) fn frame_shapes(&self, ctx: &egui::Context, layer: egui::LayerId, clip: egui::Rect) -> Vec<egui::Shape> {
        let Some(rects) = node_rects(ctx) else { return Vec::new() };
        let mut shapes = Vec::new();
        let titles = egui::Painter::new(ctx.clone(), layer, clip);
        for (i, all, title) in self.frame_rects(&rects) {
            let [r, g, b] = self.frames[i].color;
            let c = egui::Color32::from_rgb(r, g, b);
            shapes.push(egui::Shape::rect_filled(all, egui::CornerRadius::same(8), c.gamma_multiply(0.10)));
            shapes.push(egui::Shape::rect_stroke(all, egui::CornerRadius::same(8), egui::Stroke::new(1.0_f32, c.gamma_multiply(0.6)), egui::StrokeKind::Inside));
            titles.text(
                egui::pos2(title.left() + 10.0, title.center().y),
                egui::Align2::LEFT_CENTER,
                &self.frames[i].title,
                egui::FontId::proportional(13.0),
                c,
            );
        }
        shapes
    }

    pub(super) fn frame_context_menu(&mut self, ctx: &egui::Context) {
        let Some((pos, i)) = self.frame_menu else { return };
        if i >= self.frames.len() {
            self.frame_menu = None;
            return;
        }
        let mut title = self.frames[i].title.clone();
        let mut color = None;
        let (mut delete, mut select) = (false, false);
        let keep = popup(ctx, "frame_context_menu", pos, |ui| {
            ui.label(egui::RichText::new("Frame").strong());
            ui.add(egui::TextEdit::singleline(&mut title).desired_width(190.0));
            ui.horizontal(|ui| {
                for c in FRAME_COLORS {
                    let (r, resp) = ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::click());
                    ui.painter().circle_filled(r.center(), 7.0, egui::Color32::from_rgb(c[0], c[1], c[2]));
                    if resp.clicked() {
                        color = Some(c);
                    }
                }
            });
            ui.separator();
            if ui.button("Select its nodes").clicked() {
                select = true;
            }
            if ui.button("Delete frame (keeps the nodes)").clicked() {
                delete = true;
            }
        });
        if title != self.frames[i].title {
            self.frames[i].title = title;
            self.history_dirty = true;
        }
        if let Some(c) = color {
            self.frames[i].color = c;
            self.history_dirty = true;
        }
        if select {
            let members = self.frames[i].members.clone();
            self.state.selected_nodes = self
                .state
                .graph
                .nodes
                .iter()
                .filter(|(_, n)| members.contains(&n.user_data.uid))
                .map(|(id, _)| id)
                .collect();
        }
        if delete {
            self.frames.remove(i);
            self.history_dirty = true;
        }
        if !keep || delete || select {
            self.frame_menu = None;
        }
    }

    // ------------------------------------------------------------------
    // Presets and the Custom section
    // ------------------------------------------------------------------

    /// Put `settings` (a `ProjectNode` as JSON) on node `id`, keeping its
    /// identity, position and wires. Done by rebuilding the graph from a
    /// project, the same way undo works.
    fn replace_node_settings(&mut self, ctx: &egui::Context, id: ene::NodeId, settings: serde_json::Value) {
        let Some(uid) = self.state.graph.nodes.get(id).map(|n| n.user_data.uid) else { return };
        let mut proj = self.to_project(None, None);
        let Some(slot) = proj.nodes.iter_mut().find(|n| n.uid == uid) else { return };
        let Ok(mut v) = serde_json::to_value(&*slot) else { return };
        if let (Some(obj), Some(new)) = (v.as_object_mut(), settings.as_object()) {
            for (k, val) in new {
                if !["id", "uid", "x", "y", "template"].contains(&k.as_str()) {
                    obj.insert(k.clone(), val.clone());
                }
            }
        }
        match serde_json::from_value::<ProjectNode>(v) {
            Ok(n) => *slot = n,
            Err(e) => {
                self.status = format!("That preset doesn't fit this node: {e}");
                return;
            }
        }
        self.commit_history();
        self.apply_project(ctx, &proj, true, false);
        self.history_dirty = true;
        self.status = "Settings applied (Cmd/Ctrl+Z to undo).".to_owned();
    }

    fn save_preset(&mut self, id: ene::NodeId) {
        let Some(t) = self.state.graph.nodes.get(id).map(|n| n.user_data.template) else { return };
        let node = self.project_node_of(0, id);
        let json = serde_json::json!({ "format": "dithergirl-preset", "version": 1, "template": t, "node": node });
        let dir = presets_dir();
        let _ = std::fs::create_dir_all(&dir);
        let Some(path) = rfd::FileDialog::new()
            .set_directory(&dir)
            .set_file_name(format!("{}.ditherpreset", t.label().replace(['/', '\\'], "-")))
            .add_filter("Node preset", &["ditherpreset"])
            .save_file()
        else {
            return;
        };
        match serde_json::to_string_pretty(&json).map_err(|e| e.to_string()).and_then(|s| std::fs::write(&path, s).map_err(|e| e.to_string())) {
            Ok(()) => self.status = format!("Preset saved: {}", path.display()),
            Err(e) => self.status = format!("Couldn't save preset: {e}"),
        }
        self.custom_items = None;
    }

    /// Presets and groups in the settings folder (cached until something
    /// is saved or imported).
    pub(super) fn custom_items(&mut self) -> Vec<CustomItem> {
        if let Some(c) = &self.custom_items {
            return c.clone();
        }
        let mut items = Vec::new();
        let list = |dir: PathBuf, ext: &str| -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
                .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == ext)).collect())
                .unwrap_or_default();
            v.sort();
            v
        };
        for path in list(presets_dir(), "ditherpreset") {
            if let Ok((t, _)) = read_preset(&path) {
                let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                items.push(CustomItem { name, path, template: Some(t) });
            }
        }
        for path in list(groups_dir(), "dithergroup") {
            let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            items.push(CustomItem { name, path, template: None });
        }
        self.custom_items = Some(items.clone());
        items
    }

    /// Add a preset as a new node, or insert a group, near the view centre.
    pub(super) fn add_custom_item(&mut self, ctx: &egui::Context, item: &CustomItem) {
        if item.template.is_none() {
            self.insert_group_path(ctx, &item.path);
            return;
        }
        let node = match read_preset(&item.path) {
            Ok((_, n)) => n,
            Err(e) => {
                self.status = format!("Couldn't read preset: {e}");
                return;
            }
        };
        let mut node = node;
        if let Some(o) = node.as_object_mut() {
            o.insert("id".into(), serde_json::json!(0));
            o.insert("x".into(), serde_json::json!(0.0));
            o.insert("y".into(), serde_json::json!(0.0));
        }
        let proj = serde_json::json!({
            "version": ProjectFile::CURRENT_VERSION,
            "source_image_path": null,
            "active_output": null,
            "nodes": [node],
            "connections": [],
        });
        match serde_json::from_value::<ProjectFile>(proj) {
            Ok(group) => {
                self.commit_history();
                let r = self.last_editor_rect;
                let offset = (r.center() - r.min) - self.state.pan_zoom.pan - egui::vec2(110.0, 60.0);
                self.insert_group_project(ctx, &group, offset, false);
                self.status = format!("Added preset \"{}\".", item.name);
            }
            Err(e) => self.status = format!("Couldn't use preset: {e}"),
        }
    }

    /// Copy preset / group files into the settings folder.
    pub(super) fn import_custom(&mut self) {
        let Some(files) = rfd::FileDialog::new().add_filter("Presets and groups", &["ditherpreset", "dithergroup"]).pick_files() else {
            return;
        };
        let mut n = 0;
        for f in files {
            let dir = if f.extension().is_some_and(|x| x == "dithergroup") { groups_dir() } else { presets_dir() };
            let _ = std::fs::create_dir_all(&dir);
            if let Some(name) = f.file_name() {
                if std::fs::copy(&f, dir.join(name)).is_ok() {
                    n += 1;
                }
            }
        }
        self.custom_items = None;
        self.status = format!("Imported {n} file(s) into Custom.");
    }

    /// The library's "Custom" section (drawn above the categories).
    pub(super) fn custom_section(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let items = self.custom_items();
        let mut add: Option<CustomItem> = None;
        let mut delete: Option<PathBuf> = None;
        let mut export: Option<PathBuf> = None;
        egui::CollapsingHeader::new(egui::RichText::new(format!("Custom  ({})", items.len())).strong())
            .id_salt("lib_custom")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.small_button("Import...").on_hover_text("Add .ditherpreset / .dithergroup files").clicked() {
                        self.import_custom();
                    }
                    if ui.small_button("Open folder").clicked() {
                        let _ = std::fs::create_dir_all(presets_dir());
                        if let Err(e) = crate::brand::open_external(&user_templates_dir().to_string_lossy()) {
                            self.status = e;
                        }
                    }
                });
                if items.is_empty() {
                    ui.label(
                        egui::RichText::new("Right-click a node > Save preset, or File > Save Selection as Group. They appear here.")
                            .small()
                            .weak(),
                    );
                }
                for it in &items {
                    let kind = match it.template {
                        Some(t) => t.label().to_owned(),
                        None => "group".to_owned(),
                    };
                    let r = ui
                        .add(egui::Button::new(format!("{}   ·  {kind}", it.name)).min_size(egui::vec2(ui.available_width(), 22.0)))
                        .on_hover_text("Double-click to add. Right-click to export or delete.");
                    if r.double_clicked() {
                        add = Some(it.clone());
                    }
                    r.context_menu(|ui| {
                        if ui.button("Export...").clicked() {
                            export = Some(it.path.clone());
                            ui.close();
                        }
                        if ui.button("Delete").clicked() {
                            delete = Some(it.path.clone());
                            ui.close();
                        }
                    });
                }
            });
        if let Some(it) = add {
            self.add_custom_item(ctx, &it);
        }
        if let Some(p) = export {
            if let Some(dest) = rfd::FileDialog::new().set_file_name(p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()).save_file() {
                match std::fs::copy(&p, &dest) {
                    Ok(_) => self.status = format!("Exported to {}", dest.display()),
                    Err(e) => self.status = format!("Export failed: {e}"),
                }
            }
        }
        if let Some(p) = delete {
            let _ = std::fs::remove_file(&p);
            self.custom_items = None;
        }
    }

    // ------------------------------------------------------------------
    // A/B snapshots
    // ------------------------------------------------------------------

    pub(super) fn ab_store(&mut self, slot: usize) {
        self.ab[slot] = Some(self.snapshot_json());
        self.ab_current = slot;
        self.status = format!("Stored as {}. Store the other, then press \\ to flip between them.", ["A", "B"][slot]);
    }

    pub(super) fn ab_switch(&mut self, ctx: &egui::Context) {
        let other = 1 - self.ab_current;
        let Some(json) = self.ab[other].clone() else {
            self.status = format!("Nothing stored as {} yet (Graph > Store as {}).", ["A", "B"][other], ["A", "B"][other]);
            return;
        };
        // Keep edits made since the last flip.
        self.ab[self.ab_current] = Some(self.snapshot_json());
        self.commit_history();
        self.restore_snapshot(ctx, &json);
        self.ab_current = other;
        self.status = format!("Showing {}", ["A", "B"][other]);
    }

    // ------------------------------------------------------------------
    // Render queue
    // ------------------------------------------------------------------

    pub(super) fn queue_add(&mut self, animation: bool) {
        if !animation && self.video_session.is_none() {
            self.status = "Load a video first, or queue the animation instead.".to_owned();
            return;
        }
        let Some(output) = rfd::FileDialog::new()
            .set_file_name(if animation { "animation.mp4" } else { "render.mp4" })
            .add_filter("MP4", &["mp4"])
            .add_filter("ProRes 4444 with alpha", &["mov"])
            .add_filter("Animated GIF", &["gif"])
            .add_filter("PNG sequence", &["png"])
            .save_file()
        else {
            return;
        };
        let label = output.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let snapshot = self.snapshot_json();
        self.render_queue.push(QueueItem { label, snapshot, output, animation });
        self.queue_open = true;
        self.status = format!("Queued ({} waiting). Change the graph and queue more, then press Start.", self.render_queue.len());
    }

    /// Start the next queued render when the previous one has finished.
    pub(super) fn pump_queue(&mut self, ctx: &egui::Context) {
        if !self.queue_running || self.bg_render.is_some() || self.render_job.is_some() {
            return;
        }
        if self.render_queue.is_empty() {
            self.queue_running = false;
            self.status = "Render queue finished.".to_owned();
            return;
        }
        let item = self.render_queue.remove(0);
        let current = self.snapshot_json();
        self.restore_snapshot(ctx, &item.snapshot);
        let started = self.start_background_render(item.animation, item.output.clone());
        // The render took its own copy; put your graph back.
        self.restore_snapshot(ctx, &current);
        match started {
            Ok(()) => self.status = format!("Rendering {} ({} more queued)", item.label, self.render_queue.len()),
            Err(e) => self.status = format!("Queue: {} failed: {e}", item.label),
        }
    }

    pub(super) fn queue_window(&mut self, ctx: &egui::Context) {
        if !self.queue_open {
            return;
        }
        let mut open = true;
        let mut remove = None;
        let mut add: Option<bool> = None;
        egui::Window::new("Render queue").open(&mut open).default_width(360.0).show(ctx, |ui| {
            ui.label(
                egui::RichText::new("Each item remembers the graph as it was when you queued it. Renders run one after another in the background.")
                    .small()
                    .weak(),
            );
            ui.separator();
            for (i, it) in self.render_queue.iter().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(format!("{}. {}", i + 1, it.label));
                    ui.label(egui::RichText::new(if it.animation { "animation" } else { "video" }).small().weak());
                    if ui.small_button("x").clicked() {
                        remove = Some(i);
                    }
                });
            }
            if self.render_queue.is_empty() {
                ui.label(egui::RichText::new("Empty.").weak());
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("+ Video").clicked() {
                    add = Some(false);
                }
                if ui.button("+ Animation").clicked() {
                    add = Some(true);
                }
                if self.queue_running {
                    if ui.button("Stop after current").clicked() {
                        self.queue_running = false;
                    }
                } else if ui.add_enabled(!self.render_queue.is_empty(), egui::Button::new("Start")).clicked() {
                    self.queue_running = true;
                }
            });
        });
        if let Some(i) = remove {
            self.render_queue.remove(i);
        }
        if let Some(a) = add {
            self.queue_add(a);
        }
        self.queue_open = open;
    }

    // ------------------------------------------------------------------
    // Autosaved images
    // ------------------------------------------------------------------

    /// Write each node's loaded picture next to the autosave (only the
    /// ones that changed since last time), so recovery restores them.
    pub fn save_autosave_images(&self, dir: &Path) {
        let _ = std::fs::create_dir_all(dir);
        let mut sigs = match self.autosave_sigs.lock() {
            Ok(s) => s,
            Err(_) => return,
        };
        for (_, n) in self.state.graph.nodes.iter() {
            let Some(img) = &n.user_data.image else { continue };
            let mut h = std::collections::hash_map::DefaultHasher::new();
            hash_buffer_sig(Some(img), &mut h);
            let sig = std::hash::Hasher::finish(&h);
            if sigs.get(&n.user_data.uid) == Some(&sig) {
                continue;
            }
            if img.to_rgba_image().save(dir.join(format!("{}.png", n.user_data.uid))).is_ok() {
                sigs.insert(n.user_data.uid, sig);
            }
        }
    }

    /// After recovering an autosave: load each node's picture back.
    pub fn restore_autosave_images(&mut self, ctx: &egui::Context, dir: &Path) {
        let mut any = false;
        for (_, n) in self.state.graph.nodes.iter_mut() {
            let p = dir.join(format!("{}.png", n.user_data.uid));
            if n.user_data.image.is_none() && p.is_file() {
                if let Ok(img) = image::open(&p) {
                    n.user_data.image = Some(Buffer::from_dynamic_image(&img));
                    any = true;
                }
            }
        }
        if any {
            self.engine_cache = None;
            self.reevaluate(ctx);
        }
    }
}

/// The node settings inside a preset file: (template, ProjectNode JSON).
fn read_preset(path: &Path) -> Result<(EditorNodeTemplate, serde_json::Value), String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let t: EditorNodeTemplate = serde_json::from_value(v.get("template").cloned().ok_or("no template")?).map_err(|e| e.to_string())?;
    let node = v.get("node").cloned().ok_or("no node settings")?;
    Ok((t, node))
}

/// Settings of template `t` that are random seeds.
fn seed_fields(t: EditorNodeTemplate) -> Vec<&'static str> {
    t.driver_fields()
        .iter()
        .copied()
        .filter(|f| f.contains("seed") || t.fx_kind().and_then(|k| fx_index(f).and_then(|i| k.params().get(i))).is_some_and(|s| s.name == "seed"))
        .collect()
}
