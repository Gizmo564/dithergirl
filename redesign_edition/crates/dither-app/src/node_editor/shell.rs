//! The redesigned window ("Graphite Pro" combo): one menu bar with the
//! wordmark, a Cmd+K command palette, a thumbnail node library, a preview
//! side panel, a per-setting track timeline and custom-painted
//! wires. Everything here drives the same editor methods the old toolbar
//! did; nothing about evaluation or files changes.

use std::path::PathBuf;

use super::help::HelpPage;
use super::*;
use crate::brand;

/// Things the menu bar asks the surrounding app (`app.rs`) to do, because
/// they need state that lives there (source image path, preset mode...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppAction {
    OpenImage,
    OpenProject,
    SaveProject,
    SaveNodeMap,
    LoadNodeMap,
    RecoverAutosave,
    ExportImage,
    ExportSvg,
    BatchFolder,
    ShowPresets,
}

/// Every command reachable from the menus and the command palette.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Cmd {
    App(AppAction),
    Undo,
    Redo,
    Duplicate,
    Delete,
    Randomise,
    Group,
    Ungroup,
    CleanUp,
    Fit,
    Settings,
    Templates,
    ApplyTemplate(usize),
    Starter(usize),
    OpenRecent(PathBuf),
    AddMenu,
    Palette,
    Simple,
    Popout,
    Performance,
    Play,
    GoToStart,
    PreRender,
    LoadVideo,
    LoadVideoProxy(u32),
    LoadVideoB,
    LoadSoundtrack,
    RenderVideo,
    RenderAnimation,
    BakeLut,
    PlotterSvg,
    ToggleGpu,
    PreviewSelected,
    CompareSelected,
    SaveGroup,
    InsertGroup,
    AddNode(EditorNodeTemplate),
    JumpTo(ene::NodeId),
    Help(HelpPage),
    AbStore(usize),
    AbSwitch,
    RenderQueue,
}

/// Fixed entries of the palette's "Actions" section: (label, keys, command).
fn palette_actions() -> Vec<(&'static str, &'static str, Cmd)> {
    vec![
        ("Open image...", "", Cmd::App(AppAction::OpenImage)),
        ("Open project...", "Cmd+O", Cmd::App(AppAction::OpenProject)),
        ("Save project...", "Cmd+S", Cmd::App(AppAction::SaveProject)),
        ("Export image...", "Cmd+E", Cmd::App(AppAction::ExportImage)),
        ("Export SVG...", "", Cmd::App(AppAction::ExportSvg)),
        ("Export plotter SVG...", "", Cmd::PlotterSvg),
        ("Bake 3D LUT...", "", Cmd::BakeLut),
        ("Batch process a folder...", "", Cmd::App(AppAction::BatchFolder)),
        ("Load video...", "", Cmd::LoadVideo),
        ("Load video as proxy (half size)...", "", Cmd::LoadVideoProxy(2)),
        ("Load video as proxy (quarter size)...", "", Cmd::LoadVideoProxy(4)),
        ("Load video B...", "", Cmd::LoadVideoB),
        ("Load soundtrack...", "", Cmd::LoadSoundtrack),
        ("Render video...", "", Cmd::RenderVideo),
        ("Render animation...", "", Cmd::RenderAnimation),
        ("Render queue...", "", Cmd::RenderQueue),
        ("Store graph as A", "", Cmd::AbStore(0)),
        ("Store graph as B", "", Cmd::AbStore(1)),
        ("Flip between A and B", "\\", Cmd::AbSwitch),
        ("Play / pause", "Shift+Space", Cmd::Play),
        ("Pre-render for smooth playback", "", Cmd::PreRender),
        ("Undo", "Cmd+Z", Cmd::Undo),
        ("Redo", "Shift+Cmd+Z", Cmd::Redo),
        ("Duplicate selection", "Cmd+D", Cmd::Duplicate),
        ("Delete selection", "Delete", Cmd::Delete),
        ("Randomise selection", "Shift+R", Cmd::Randomise),
        ("Group selection", "Cmd+G", Cmd::Group),
        ("Ungroup", "Shift+Cmd+G", Cmd::Ungroup),
        ("Clean up layout", "", Cmd::CleanUp),
        ("Fit all nodes", "F", Cmd::Fit),
        ("Preview selected node", "P", Cmd::PreviewSelected),
        ("Compare selected node", "Shift+P", Cmd::CompareSelected),
        ("Templates...", "", Cmd::Templates),
        ("Simple mode", "", Cmd::Simple),
        ("Pop-out preview", "", Cmd::Popout),
        ("Performance mode", "", Cmd::Performance),
        ("Toggle GPU", "", Cmd::ToggleGpu),
        ("Settings...", "Cmd+,", Cmd::Settings),
        ("Keyboard shortcuts", "?", Cmd::Help(HelpPage::Shortcuts)),
        ("User guide", "F1", Cmd::Help(HelpPage::Guide)),
        ("Node reference", "", Cmd::Help(HelpPage::Nodes)),
        ("System check", "", Cmd::Help(HelpPage::System)),
        ("Classic presets screen", "", Cmd::App(AppAction::ShowPresets)),
    ]
}

/// Fuzzy-ish match score: whole-substring beats in-order letters; `None`
/// when the letters don't appear in order at all.
fn match_score(hay: &str, needle: &str) -> Option<i32> {
    if needle.is_empty() {
        return Some(0);
    }
    let h = hay.to_lowercase();
    if let Some(p) = h.find(needle) {
        return Some(1000 - p as i32 * 4 - h.len() as i32);
    }
    let mut it = h.chars();
    let mut gaps = 0;
    for c in needle.chars() {
        let mut found = false;
        for hc in it.by_ref() {
            if hc == c {
                found = true;
                break;
            }
            gaps += 1;
        }
        if !found {
            return None;
        }
    }
    Some(400 - gaps * 3)
}

/// One palette row ready to draw.
struct PalRow {
    group: &'static str,
    label: String,
    detail: String,
    keys: String,
    thumb: Option<EditorNodeTemplate>,
    cmd: Cmd,
    score: i32,
}

/// Small helper: a menu entry with a shortcut hint; closes the menu.
fn item(ui: &mut egui::Ui, label: &str, keys: &str, enabled: bool) -> bool {
    let clicked = ui.add_enabled(enabled, egui::Button::new(label).shortcut_text(keys)).clicked();
    if clicked {
        ui.close();
    }
    clicked
}

impl NodeEditorScreen {
    /// Hand an app-level request to `app.rs` (drained every frame).
    pub fn take_app_actions(&mut self) -> Vec<AppAction> {
        std::mem::take(&mut self.app_actions)
    }

    /// Show a message from `app.rs` in the status line.
    pub fn set_status(&mut self, msg: String) {
        self.status = msg;
    }

    /// `app.rs` tells us whether there's an autosave to recover.
    pub fn set_autosave_available(&mut self, yes: bool) {
        self.autosave_available = yes;
    }

    /// File > Open Image: feed the picture to the graph's source; on an
    /// empty graph, start one (Image Input -> Image Output) so it shows.
    pub fn open_image_buffer(&mut self, ctx: &egui::Context, img: Buffer) {
        let has_source = self.state.graph.nodes.iter().any(|(_, n)| {
            matches!(n.user_data.template, EditorNodeTemplate::ImageInput | EditorNodeTemplate::VideoFrameIn)
        });
        if !has_source {
            let input = self.add_node_from_template(EditorNodeTemplate::ImageInput, egui::pos2(60.0, 120.0));
            let output = self.add_node_from_template(EditorNodeTemplate::ImageOutput, egui::pos2(420.0, 120.0));
            self.connect(input, "image", output, "image");
            self.active_output = Some(output);
        }
        self.set_primary_source_image(img);
        self.engine_cache = None;
        self.reevaluate(ctx);
    }

    // ------------------------------------------------------------------
    // Menu bar
    // ------------------------------------------------------------------

    pub(super) fn menu_bar(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let mut cmds: Vec<Cmd> = Vec::new();
        egui::Panel::top("shell_menu_bar").show_inside(ui, |ui| {
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                brand::wordmark(ui, 22.0);
                ui.add_space(10.0);
                let has_sel = !self.state.selected_nodes.is_empty();
                let has_result = self.last_result.is_some();
                let busy = self.render_job.is_some() || self.bg_render.is_some();

                ui.menu_button("File", |ui| {
                    if item(ui, "Open Image...", "", true) {
                        cmds.push(Cmd::App(AppAction::OpenImage));
                    }
                    if item(ui, "Open Project...", "Cmd+O", true) {
                        cmds.push(Cmd::App(AppAction::OpenProject));
                    }
                    ui.menu_button("Open Recent", |ui| {
                        if self.recent.is_empty() {
                            ui.label(egui::RichText::new("Nothing yet").weak());
                        }
                        for p in self.recent.clone() {
                            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            if item(ui, &name, "", true) {
                                cmds.push(Cmd::OpenRecent(p));
                            }
                        }
                    });
                    if item(ui, "Save Project...", "Cmd+S", true) {
                        cmds.push(Cmd::App(AppAction::SaveProject));
                    }
                    ui.separator();
                    if item(ui, "Save Node Map...", "", true) {
                        cmds.push(Cmd::App(AppAction::SaveNodeMap));
                    }
                    if item(ui, "Load Node Map...", "", true) {
                        cmds.push(Cmd::App(AppAction::LoadNodeMap));
                    }
                    if self.autosave_available && item(ui, "Recover Autosave", "", true) {
                        cmds.push(Cmd::App(AppAction::RecoverAutosave));
                    }
                    ui.separator();
                    if item(ui, "Load Video...", "", true) {
                        cmds.push(Cmd::LoadVideo);
                    }
                    ui.menu_button("Load Video as Proxy", |ui| {
                        ui.label(egui::RichText::new("Edit on a smaller copy; Render Video still uses the full-size original.").small().weak());
                        if item(ui, "Half size...", "", true) {
                            cmds.push(Cmd::LoadVideoProxy(2));
                        }
                        if item(ui, "Quarter size...", "", true) {
                            cmds.push(Cmd::LoadVideoProxy(4));
                        }
                    });
                    if item(ui, "Load Video B...", "", true) {
                        cmds.push(Cmd::LoadVideoB);
                    }
                    if item(ui, "Soundtrack...", "", true) {
                        cmds.push(Cmd::LoadSoundtrack);
                    }
                    ui.separator();
                    if item(ui, "Export Image...", "Cmd+E", has_result) {
                        cmds.push(Cmd::App(AppAction::ExportImage));
                    }
                    if item(ui, "Export SVG...", "", has_result) {
                        cmds.push(Cmd::App(AppAction::ExportSvg));
                    }
                    if item(ui, "Export Plotter SVG...", "", has_result) {
                        cmds.push(Cmd::PlotterSvg);
                    }
                    if item(ui, "Bake 3D LUT (.cube)...", "", has_result) {
                        cmds.push(Cmd::BakeLut);
                    }
                    if item(ui, "Batch Process Folder...", "", true) {
                        cmds.push(Cmd::App(AppAction::BatchFolder));
                    }
                    ui.separator();
                    if item(ui, "Save Selection as Group...", "", has_sel) {
                        cmds.push(Cmd::SaveGroup);
                    }
                    if item(ui, "Insert Group...", "", true) {
                        cmds.push(Cmd::InsertGroup);
                    }
                });

                ui.menu_button("Edit", |ui| {
                    if item(ui, "Undo", "Cmd+Z", !self.undo_stack.is_empty() || self.history_dirty) {
                        cmds.push(Cmd::Undo);
                    }
                    if item(ui, "Redo", "Shift+Cmd+Z", !self.redo_stack.is_empty()) {
                        cmds.push(Cmd::Redo);
                    }
                    ui.separator();
                    if item(ui, "Duplicate", "Cmd+D", has_sel) {
                        cmds.push(Cmd::Duplicate);
                    }
                    if item(ui, "Delete", "Delete", has_sel) {
                        cmds.push(Cmd::Delete);
                    }
                    if item(ui, "Randomise Settings", "Shift+R", has_sel) {
                        cmds.push(Cmd::Randomise);
                    }
                    ui.separator();
                    if item(ui, "Settings...", "Cmd+,", true) {
                        cmds.push(Cmd::Settings);
                    }
                });

                ui.menu_button("Graph", |ui| {
                    if item(ui, "Add Node...", "Space", true) {
                        cmds.push(Cmd::AddMenu);
                    }
                    if item(ui, "Command Palette...", "Cmd+K", true) {
                        cmds.push(Cmd::Palette);
                    }
                    ui.separator();
                    if item(ui, "Group Selection", "Cmd+G", has_sel) {
                        cmds.push(Cmd::Group);
                    }
                    if item(ui, "Ungroup", "Shift+Cmd+G", has_sel) {
                        cmds.push(Cmd::Ungroup);
                    }
                    if item(ui, "Clean Up Layout", "", true) {
                        cmds.push(Cmd::CleanUp);
                    }
                    ui.separator();
                    if item(ui, "Preview Selected", "P", has_sel) {
                        cmds.push(Cmd::PreviewSelected);
                    }
                    if item(ui, "Compare Selected (wipe)", "Shift+P", has_sel) {
                        cmds.push(Cmd::CompareSelected);
                    }
                    ui.separator();
                    if item(ui, "Store as A", "", true) {
                        cmds.push(Cmd::AbStore(0));
                    }
                    if item(ui, "Store as B", "", true) {
                        cmds.push(Cmd::AbStore(1));
                    }
                    if item(ui, "Flip A / B", "\\", self.ab.iter().any(|a| a.is_some())) {
                        cmds.push(Cmd::AbSwitch);
                    }
                    ui.separator();
                    if item(ui, "Templates...", "", true) {
                        cmds.push(Cmd::Templates);
                    }
                    ui.menu_button("Starters", |ui| {
                        for (i, name) in STARTERS.iter().enumerate() {
                            if item(ui, name, "", true) {
                                cmds.push(Cmd::Starter(i));
                            }
                        }
                    });
                    ui.checkbox(&mut self.simple_mode, "Simple mode (sliders only)");
                });

                ui.menu_button("View", |ui| {
                    if item(ui, "Fit All Nodes", "F", true) {
                        cmds.push(Cmd::Fit);
                    }
                    ui.separator();
                    ui.checkbox(&mut self.show_library, "Library  (1)");
                    ui.checkbox(&mut self.show_preview_panel, "Preview panel  (3)");
                    ui.checkbox(&mut self.show_minimap, "Mini-map");
                    if ui.checkbox(&mut self.node_thumbs_on, "Thumbnails on nodes").changed() {
                        set_setting("node_thumbs", serde_json::json!(self.node_thumbs_on));
                    }
                    if ui.checkbox(&mut self.wire_anim, "Animated wires on selection").changed() {
                        set_setting("wire_anim", serde_json::json!(self.wire_anim));
                    }
                    if ui
                        .checkbox(&mut self.seed_lock, "Lock seeds when randomising")
                        .changed()
                    {
                        set_setting("seed_lock", serde_json::json!(self.seed_lock));
                    }
                    ui.separator();
                    ui.checkbox(&mut self.preview_popout, "Pop-out preview window");
                    if ui.checkbox(&mut self.performance, "Performance mode").changed() {
                        self.preview_popout = self.performance;
                    }
                    ui.separator();
                    ui.menu_button("Theme", |ui| {
                        for (i, name) in THEMES.iter().enumerate() {
                            if ui.selectable_label(self.theme == i as u8, *name).clicked() {
                                self.theme = i as u8;
                                set_setting("theme", serde_json::json!(i));
                                ui.close();
                            }
                        }
                    });
                    ui.menu_button("Accent", |ui| self.accent_menu(ui));
                    ui.separator();
                    if item(ui, "Classic Presets Screen", "", true) {
                        cmds.push(Cmd::App(AppAction::ShowPresets));
                    }
                });

                ui.menu_button("Render", |ui| {
                    let play = if self.playing { "Pause" } else { "Play" };
                    if item(ui, play, "Shift+Space", self.render_job.is_none()) {
                        cmds.push(Cmd::Play);
                    }
                    if item(ui, "Go to Start", "", true) {
                        cmds.push(Cmd::GoToStart);
                    }
                    ui.checkbox(&mut self.play_loop, "Loop playback");
                    if item(ui, "Pre-render Frames", "", self.prerender.is_none() && !busy) {
                        cmds.push(Cmd::PreRender);
                    }
                    ui.separator();
                    if item(ui, "Render Video...", "", self.video_session.is_some() && !busy) {
                        cmds.push(Cmd::RenderVideo);
                    }
                    if item(ui, "Render Animation...", "", !busy) {
                        cmds.push(Cmd::RenderAnimation);
                    }
                    if item(ui, "Render Queue...", "", true) {
                        cmds.push(Cmd::RenderQueue);
                    }
                    ui.menu_button("Render Size", |ui| {
                        for (v, l) in [(1u32, "Full"), (2, "1/2 (about 4x faster)"), (3, "1/3"), (4, "1/4")] {
                            if ui.selectable_label(self.render_downscale == v, l).clicked() {
                                self.render_downscale = v;
                                ui.close();
                            }
                        }
                    });
                    ui.separator();
                    ui.checkbox(&mut self.auto_preview, "Auto preview resolution");
                    if ui.checkbox(&mut self.linear_dither, "Linear-light dithering").changed() {
                        self.pending_reeval = true;
                    }
                    let mut gpu = self.gpu_enabled;
                    if ui.checkbox(&mut gpu, "Use the GPU").changed() {
                        cmds.push(Cmd::ToggleGpu);
                    }
                });

                ui.menu_button("Help", |ui| self.help_menu(ui));

                // Right side: search, status, render, accent.
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let accent = ui.visuals().selection.bg_fill;
                    ui.menu_button(egui::RichText::new("Accent").color(accent).strong(), |ui| self.accent_menu(ui))
                        .response
                        .on_hover_text("Accent colour");
                    let render_label = match (&self.render_job, &self.bg_render) {
                        (Some(j), _) => format!("Rendering {}%", j.next * 100 / j.total.max(1)),
                        (_, Some(bg)) => {
                            use std::sync::atomic::Ordering;
                            let (d, t) = (bg.progress.load(Ordering::Relaxed), bg.total.load(Ordering::Relaxed));
                            format!("Rendering {}%", d * 100 / t.max(1))
                        }
                        _ => "Render".to_owned(),
                    };
                    let render_btn = egui::Button::new(egui::RichText::new(render_label).strong().color(egui::Color32::WHITE))
                        .fill(accent);
                    if ui.add_enabled(!busy, render_btn).on_hover_text("Render the video (or the still's animation)").clicked() {
                        cmds.push(if self.video_session.is_some() { Cmd::RenderVideo } else { Cmd::RenderAnimation });
                    }
                    let pill = match &self.last_result {
                        Some(b) => format!(
                            "{}x{} · {} · {:.0} ms",
                            b.width,
                            b.height,
                            if self.gpu_enabled && self.gpu.is_some() { "GPU" } else { "CPU" },
                            self.last_eval_ms
                        ),
                        None => "no output".to_owned(),
                    };
                    ui.label(egui::RichText::new(pill).monospace().small().weak());
                    if ui
                        .add(egui::Button::new(
                            egui::RichText::new("Search nodes, actions...   Cmd+K").weak(),
                        ))
                        .clicked()
                    {
                        cmds.push(Cmd::Palette);
                    }
                });
            });
            // Group breadcrumb.
            if let Some(frame) = self.group_stack.last() {
                let name = frame.name.clone();
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!("Inside group \"{name}\""))
                            .strong()
                            .color(egui::Color32::from_rgb(255, 200, 80)),
                    );
                    if ui.small_button("Back to parent  (Esc)").clicked() {
                        self.pending_exit_group = true;
                    }
                });
            }
            ui.add_space(2.0);
        });
        if std::mem::take(&mut self.pending_exit_group) {
            self.exit_group(ctx);
        }
        for c in cmds {
            self.run_cmd(ctx, c);
        }
    }

    fn accent_menu(&mut self, ui: &mut egui::Ui) {
        for (i, (name, rgb)) in ACCENTS.iter().enumerate() {
            let c = egui::Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
            let clicked = ui
                .horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 6.0, c);
                    ui.selectable_label(self.accent == i as u8, *name).clicked()
                })
                .inner;
            if clicked {
                self.accent = i as u8;
                set_setting("accent", serde_json::json!(i));
                ui.close();
            }
        }
    }

    /// Cmd+K, Cmd+, (checked before the editor's own shortcuts).
    pub(super) fn shell_shortcuts(&mut self, ctx: &egui::Context) {
        let (k, comma) = ctx.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::COMMAND, egui::Key::K),
                i.consume_key(egui::Modifiers::COMMAND, egui::Key::Comma),
            )
        });
        if k {
            self.run_cmd(ctx, Cmd::Palette);
        }
        if comma {
            self.settings_open = !self.settings_open;
        }
        // \ flips between the A and B snapshots (not while typing).
        if !ctx.egui_wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Backslash)) {
            self.ab_switch(ctx);
        }
    }

    // ------------------------------------------------------------------
    // Commands
    // ------------------------------------------------------------------

    pub(super) fn run_cmd(&mut self, ctx: &egui::Context, cmd: Cmd) {
        match cmd {
            Cmd::App(a) => self.app_actions.push(a),
            Cmd::Undo => self.undo(ctx),
            Cmd::Redo => self.redo(ctx),
            Cmd::Duplicate => self.duplicate_selected(ctx),
            Cmd::Delete => self.delete_selected(ctx),
            Cmd::Randomise => {
                for id in self.selected_existing() {
                    self.randomise_node(id);
                }
                self.reevaluate(ctx);
            }
            Cmd::Group => self.group_selected(ctx),
            Cmd::Ungroup => {
                let g = self
                    .selected_existing()
                    .into_iter()
                    .find(|id| self.state.graph.nodes.get(*id).is_some_and(|n| n.user_data.template == EditorNodeTemplate::Group));
                match g {
                    Some(g) => self.ungroup(ctx, g),
                    None => self.status = "Select a Group node to ungroup.".to_owned(),
                }
            }
            Cmd::CleanUp => self.clean_up_layout(),
            Cmd::Fit => self.frame_all(),
            Cmd::Settings => self.settings_open = !self.settings_open,
            Cmd::Templates => {
                if self.templates.is_empty() {
                    self.reload_templates();
                }
                self.templates_open = !self.templates_open;
            }
            Cmd::ApplyTemplate(i) => self.apply_template(ctx, i),
            Cmd::Starter(i) => self.load_starter(ctx, i),
            Cmd::OpenRecent(p) => match self.load_project(ctx, &p) {
                Ok(_) => self.status = format!("Opened {}", p.display()),
                Err(e) => self.status = format!("Couldn't open {}: {e}", p.display()),
            },
            Cmd::AddMenu => {
                let r = self.last_editor_rect;
                if r.is_positive() {
                    let p = r.center();
                    let graph_pos = p - self.state.pan_zoom.pan - r.min.to_vec2();
                    self.add_menu = Some((p, graph_pos));
                    self.add_menu_search.clear();
                }
            }
            Cmd::Palette => {
                self.palette_open = !self.palette_open;
                self.palette_query.clear();
                self.palette_sel = 0;
            }
            Cmd::Simple => self.simple_mode = !self.simple_mode,
            Cmd::Popout => self.preview_popout = !self.preview_popout,
            Cmd::Performance => {
                self.performance = !self.performance;
                self.preview_popout = self.performance;
            }
            Cmd::Play => self.toggle_play(),
            Cmd::GoToStart => {
                if self.video_session.is_some() {
                    self.set_working_frame(ctx, 0);
                } else {
                    self.current_time = 0.0;
                    self.reevaluate(ctx);
                }
            }
            Cmd::PreRender => self.start_prerender(),
            Cmd::LoadVideo | Cmd::LoadVideoProxy(_) => {
                self.video_proxy = if let Cmd::LoadVideoProxy(p) = cmd { p.max(1) } else { 1 };
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
                    .pick_file()
                {
                    self.status = "Extracting video frames...".to_owned();
                    self.load_video(ctx, path);
                }
            }
            Cmd::LoadVideoB => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
                    .pick_file()
                {
                    self.status = "Extracting second video's frames...".to_owned();
                    self.load_video_b(ctx, path);
                }
            }
            Cmd::LoadSoundtrack => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Audio or video", &["mp3", "wav", "flac", "ogg", "m4a", "aac", "aiff", "aif", "mp4", "mov", "mkv", "webm"])
                    .pick_file()
                {
                    match load_audio_envelope(&path, true) {
                        Ok(env) => {
                            self.status = format!("Soundtrack: {:.1}s from {}", env.duration, path.display());
                            self.soundtrack = Some((path, env));
                            self.history_dirty = true;
                            self.reevaluate(ctx);
                        }
                        Err(e) => self.status = format!("Couldn't load audio: {e}"),
                    }
                }
            }
            Cmd::RenderVideo => {
                if self.video_session.is_none() {
                    self.status = "Load a video first (File > Load Video).".to_owned();
                    return;
                }
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("MP4", &["mp4"])
                    .add_filter("ProRes 4444 with alpha", &["mov"])
                    .add_filter("Animated GIF (optimised palette)", &["gif"])
                    .add_filter("PNG sequence", &["png"])
                    .set_file_name("dithered.mp4")
                    .save_file()
                {
                    match self.start_background_render(false, path) {
                        Ok(()) => self.status = "Rendering video...".to_owned(),
                        Err(e) => self.status = format!("Video render failed: {e}"),
                    }
                }
            }
            Cmd::RenderAnimation => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("animation.mp4")
                    .add_filter("MP4 video", &["mp4"])
                    .add_filter("ProRes 4444 with alpha", &["mov"])
                    .add_filter("Animated GIF", &["gif"])
                    .add_filter("PNG sequence", &["png"])
                    .save_file()
                {
                    match self.start_background_render(true, path) {
                        Ok(()) => self.status = "Rendering animation...".to_owned(),
                        Err(e) => self.status = format!("Animation render failed: {e}"),
                    }
                }
            }
            Cmd::BakeLut => self.bake_lut(ctx),
            Cmd::PlotterSvg => self.export_plotter_svg(),
            Cmd::ToggleGpu => {
                self.gpu_enabled = !self.gpu_enabled;
                if self.gpu_enabled && self.gpu.is_none() {
                    self.gpu = crate::gpu::GpuContext::new();
                    if self.gpu.is_none() {
                        self.gpu_enabled = false;
                        self.status = "No usable GPU found -- staying on the CPU.".to_owned();
                    }
                }
                save_app_settings(self.gpu_enabled);
                self.engine_cache = None;
                self.reevaluate(ctx);
            }
            Cmd::PreviewSelected => {
                let pick = self.selected_existing().into_iter().find(|id| {
                    self.state.graph.nodes.get(*id).is_some_and(|n| {
                        n.user_data.template == EditorNodeTemplate::ImageOutput || n.user_data.template.ports().1.first() == Some(&"image")
                    })
                });
                match pick {
                    Some(id) => {
                        self.active_output = Some(id);
                        self.reevaluate(ctx);
                    }
                    None => self.status = "Select a node with an image output to preview it.".to_owned(),
                }
            }
            Cmd::CompareSelected => {
                if self.set_compare_from_selection() {
                    self.reevaluate(ctx);
                }
            }
            Cmd::SaveGroup => self.save_selection_as_group(),
            Cmd::InsertGroup => self.insert_group_from_file(ctx),
            Cmd::AddNode(t) => self.palette_add_node(ctx, t),
            Cmd::JumpTo(id) => {
                if let Some(pos) = self.state.node_positions.get(id).copied() {
                    let r = self.last_editor_rect;
                    self.state.pan_zoom.pan = r.size() * 0.5 - pos.to_vec2() - egui::vec2(100.0, 60.0);
                    self.state.selected_nodes = vec![id];
                }
            }
            Cmd::AbStore(slot) => self.ab_store(slot.min(1)),
            Cmd::AbSwitch => self.ab_switch(ctx),
            Cmd::RenderQueue => self.queue_open = true,
            Cmd::Help(p) => {
                self.help_search.clear();
                self.help_page = Some(p);
            }
        }
    }

    /// Add a node from the palette: placed to the right of the selected
    /// node and wired after it when the types line up, else at the centre.
    fn palette_add_node(&mut self, ctx: &egui::Context, t: EditorNodeTemplate) {
        let sel = self.state.selected_nodes.first().copied().filter(|id| self.state.graph.nodes.get(*id).is_some());
        let pos = match sel.and_then(|id| self.state.node_positions.get(id).copied()) {
            Some(p) => p + egui::vec2(260.0, 0.0),
            None => {
                let r = self.last_editor_rect;
                r.center() - self.state.pan_zoom.pan - r.min.to_vec2()
            }
        };
        let id = self.add_node_from_template(t, pos);
        if let Some(prev) = sel {
            let pt = self.state.graph.nodes[prev].user_data.template;
            let out_ok = pt.ports().1.first() == Some(&"image") && !pt.outputs_mask();
            let (ins, _) = t.ports();
            if out_ok && ins.first() == Some(&"image") && !t.is_mask_input("image") {
                self.connect(prev, "image", id, "image");
                self.reevaluate(ctx);
            }
        }
        self.state.selected_nodes = vec![id];
        self.status = format!("Added \"{}\".", t.label());
    }

    // ------------------------------------------------------------------
    // Command palette
    // ------------------------------------------------------------------

    pub(super) fn command_palette(&mut self, ctx: &egui::Context) {
        if !self.palette_open {
            return;
        }
        if self.templates.is_empty() {
            self.reload_templates();
        }
        let raw = self.palette_query.clone();
        let (mode, q) = match raw.chars().next() {
            Some(c @ ('>' | '#' | '@')) => (Some(c), raw[1..].trim().to_lowercase()),
            _ => (None, raw.trim().to_lowercase()),
        };
        let mut rows: Vec<PalRow> = Vec::new();
        if mode.is_none() {
            for t in EditorNodeTemplate::listed() {
                let s1 = match_score(t.label(), &q);
                let s2 = match_score(t.description(), &q).map(|s| s / 4);
                if let Some(s) = s1.or(s2) {
                    rows.push(PalRow {
                        group: "Nodes",
                        label: t.label().to_owned(),
                        detail: format!("{} · {}", t.category().label(), t.description()),
                        keys: "Enter add".to_owned(),
                        thumb: Some(t),
                        cmd: Cmd::AddNode(t),
                        score: s + 50,
                    });
                }
            }
        }
        if mode.is_none() || mode == Some('#') {
            for (i, e) in self.templates.iter().enumerate() {
                if let Some(s) = match_score(&e.name, &q) {
                    rows.push(PalRow {
                        group: "Templates",
                        label: e.name.clone(),
                        detail: e.description.clone(),
                        keys: String::new(),
                        thumb: None,
                        cmd: Cmd::ApplyTemplate(i),
                        score: s + 20,
                    });
                }
            }
        }
        if mode.is_none() || mode == Some('>') {
            for (label, keys, cmd) in palette_actions() {
                if let Some(s) = match_score(label, &q) {
                    rows.push(PalRow { group: "Actions", label: label.to_owned(), detail: String::new(), keys: keys.to_owned(), thumb: None, cmd, score: s });
                }
            }
            for p in self.recent.clone() {
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                if let Some(s) = match_score(&name, &q) {
                    rows.push(PalRow {
                        group: "Recent",
                        label: name,
                        detail: p.display().to_string(),
                        keys: String::new(),
                        thumb: None,
                        cmd: Cmd::OpenRecent(p),
                        score: s - 30,
                    });
                }
            }
        }
        if mode == Some('@') {
            for (id, n) in self.state.graph.nodes.iter() {
                let label = format!("{} #{}", n.user_data.template.label(), n.user_data.uid % 1000);
                if let Some(s) = match_score(&label, &q) {
                    rows.push(PalRow {
                        group: "In this graph",
                        label,
                        detail: String::new(),
                        keys: "Enter jump".to_owned(),
                        thumb: Some(n.user_data.template),
                        cmd: Cmd::JumpTo(id),
                        score: s,
                    });
                }
            }
        }
        rows.sort_by(|a, b| b.score.cmp(&a.score));
        rows.truncate(40);
        // Group again (stable) so headings stay together, best group first.
        let order: Vec<&'static str> = {
            let mut seen = Vec::new();
            for r in &rows {
                if !seen.contains(&r.group) {
                    seen.push(r.group);
                }
            }
            seen
        };
        rows.sort_by_key(|r| order.iter().position(|g| *g == r.group).unwrap_or(99));
        let n = rows.len();
        let (down, up, enter, esc) = ctx.input_mut(|i| {
            (
                i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown),
                i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp),
                i.consume_key(egui::Modifiers::NONE, egui::Key::Enter),
                i.consume_key(egui::Modifiers::NONE, egui::Key::Escape),
            )
        });
        if down && n > 0 {
            self.palette_sel = (self.palette_sel + 1) % n;
        }
        if up && n > 0 {
            self.palette_sel = (self.palette_sel + n - 1) % n;
        }
        self.palette_sel = self.palette_sel.min(n.saturating_sub(1));
        let mut chosen: Option<Cmd> = None;
        if enter {
            chosen = rows.get(self.palette_sel).map(|r| r.cmd.clone());
        }
        let screen = ctx.content_rect();
        let width = 620.0_f32.min(screen.width() - 40.0);
        let accent = ctx.global_style().visuals.selection.bg_fill;
        // Dim the window behind.
        egui::Area::new(egui::Id::new("palette_scrim"))
            .order(egui::Order::Foreground)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let (r, resp) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
                ui.painter().rect_filled(r, egui::CornerRadius::ZERO, egui::Color32::from_black_alpha(110));
                if resp.clicked() {
                    self.palette_open = false;
                }
            });
        egui::Area::new(egui::Id::new("command_palette"))
            .order(egui::Order::Tooltip)
            .fixed_pos(egui::pos2(screen.center().x - width / 2.0, screen.top() + 90.0))
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).inner_margin(egui::Margin::same(10)).show(ui, |ui| {
                    ui.set_width(width);
                    let te = ui.add(
                        egui::TextEdit::singleline(&mut self.palette_query)
                            .hint_text("Search nodes, actions, templates   ( > actions   # templates   @ jump to node )")
                            .desired_width(width)
                            .font(egui::TextStyle::Heading),
                    );
                    te.request_focus();
                    if te.changed() {
                        self.palette_sel = 0;
                    }
                    ui.separator();
                    egui::ScrollArea::vertical().max_height(380.0).show(ui, |ui| {
                        let mut last_group = "";
                        for (i, r) in rows.iter().enumerate() {
                            if r.group != last_group {
                                ui.add_space(4.0);
                                ui.label(egui::RichText::new(r.group.to_uppercase()).small().weak());
                                last_group = r.group;
                            }
                            let selected = i == self.palette_sel;
                            let resp = ui
                                .horizontal(|ui| {
                                    if let Some(t) = r.thumb {
                                        match self.lib_thumbs.get(&t) {
                                            Some(Some(tex)) => {
                                                ui.image((tex.id(), egui::vec2(36.0, 24.0)));
                                            }
                                            _ => {
                                                let (rr, _) = ui.allocate_exact_size(egui::vec2(36.0, 24.0), egui::Sense::hover());
                                                ui.painter().rect_filled(rr, egui::CornerRadius::same(3), category_color(t.category(), self.theme));
                                            }
                                        }
                                    } else {
                                        let (rr, _) = ui.allocate_exact_size(egui::vec2(36.0, 24.0), egui::Sense::hover());
                                        ui.painter().rect_filled(rr, egui::CornerRadius::same(3), ui.visuals().faint_bg_color);
                                        let glyph = match r.group {
                                            "Templates" => "#",
                                            "Recent" => "~",
                                            _ => ">",
                                        };
                                        ui.painter().text(rr.center(), egui::Align2::CENTER_CENTER, glyph, egui::FontId::monospace(13.0), ui.visuals().weak_text_color());
                                    }
                                    ui.vertical(|ui| {
                                        ui.label(egui::RichText::new(&r.label).strong());
                                        if !r.detail.is_empty() {
                                            let d: String = r.detail.chars().take(90).collect();
                                            ui.label(egui::RichText::new(d).small().weak());
                                        }
                                    });
                                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                        ui.label(egui::RichText::new(&r.keys).monospace().small().weak());
                                    });
                                })
                                .response;
                            if selected {
                                ui.painter().rect_stroke(
                                    resp.rect.expand(2.0),
                                    egui::CornerRadius::same(5),
                                    egui::Stroke::new(1.0_f32, accent),
                                    egui::StrokeKind::Outside,
                                );
                                if down || up {
                                    resp.scroll_to_me(None);
                                }
                            }
                            let click = ui.interact(resp.rect, egui::Id::new(("palette_row", i)), egui::Sense::click());
                            if click.clicked() {
                                chosen = Some(r.cmd.clone());
                            }
                            if click.hovered() && ctx.input(|i| i.pointer.delta() != egui::Vec2::ZERO) {
                                self.palette_sel = i;
                            }
                        }
                        if rows.is_empty() {
                            ui.label(egui::RichText::new("No matches.").weak());
                        }
                    });
                    ui.separator();
                    ui.label(
                        egui::RichText::new("Up/Down move   Enter run   Esc close   -  nodes are added after the selected node")
                            .small()
                            .weak(),
                    );
                });
            });
        if esc {
            self.palette_open = false;
        }
        if let Some(c) = chosen {
            self.palette_open = false;
            self.run_cmd(ctx, c);
        }
    }

    // ------------------------------------------------------------------
    // Library (collapsible categories + thumbnail tiles)
    // ------------------------------------------------------------------

    /// Render one library thumbnail per frame-budget: every template run on
    /// the shared sample photo through a tiny headless graph.
    fn library_thumb(&mut self, ctx: &egui::Context, t: EditorNodeTemplate) -> Option<egui::TextureHandle> {
        if let Some(v) = self.lib_thumbs.get(&t) {
            return v.clone();
        }
        if self.lib_thumb_budget == 0 {
            return None;
        }
        self.lib_thumb_budget -= 1;
        let tex = self.make_node_thumb(ctx, t);
        self.lib_thumbs.insert(t, tex.clone());
        tex
    }

    /// Startup splash: the library tiles that get a preview picture.
    pub fn startup_thumbnails(&self) -> Vec<EditorNodeTemplate> {
        EditorNodeTemplate::listed()
            .filter(|t| t.ports().1.first() == Some(&"image") && *t != EditorNodeTemplate::Group)
            .filter(|t| !self.lib_thumbs.contains_key(t))
            .collect()
    }

    /// Startup splash: make one library preview now (from the disk cache
    /// when there is one). Returns the node's name for the progress line.
    pub fn startup_make_thumbnail(&mut self, ctx: &egui::Context, t: EditorNodeTemplate) -> &'static str {
        if !self.lib_thumbs.contains_key(&t) {
            let tex = self.make_node_thumb(ctx, t);
            self.lib_thumbs.insert(t, tex);
        }
        t.label()
    }

    fn make_node_thumb(&mut self, ctx: &egui::Context, t: EditorNodeTemplate) -> Option<egui::TextureHandle> {
        let (ins, outs) = t.ports();
        if outs.first() != Some(&"image") || t == EditorNodeTemplate::Group {
            return None;
        }
        // Previews are cached on disk per app version, so only the first
        // launch after an update has to render them all.
        let cache = thumb_cache_dir().join(format!("{t:?}.png"));
        if let Ok(img) = image::open(&cache) {
            let rgba = img.to_rgba8();
            let image = egui::ColorImage::from_rgba_unmultiplied([rgba.width() as usize, rgba.height() as usize], rgba.as_raw());
            return Some(ctx.load_texture(format!("lib_thumb_{t:?}"), image, egui::TextureOptions::LINEAR));
        }
        if self.sample_img.is_none() {
            self.sample_img = Some(brand::sample_image());
        }
        let src = self.sample_img.clone()?;
        let tname = serde_json::to_value(t).ok()?;
        let graph = if ins.is_empty() {
            serde_json::json!({
                "nodes": [
                    {"template": tname, "x": 0, "y": 0},
                    {"template": "ImageOutput", "x": 300, "y": 0}
                ],
                "connections": [{"from_node": 0, "from_port": "image", "to_node": 1, "to_port": "image"}],
                "active_output": 1
            })
        } else {
            serde_json::json!({
                "nodes": [
                    {"template": "ImageInput", "x": 0, "y": 0},
                    {"template": tname, "x": 300, "y": 0},
                    {"template": "ImageOutput", "x": 600, "y": 0}
                ],
                "connections": [
                    {"from_node": 0, "from_port": "image", "to_node": 1, "to_port": t.primary_input_port()},
                    {"from_node": 1, "from_port": "image", "to_node": 2, "to_port": "image"}
                ],
                "active_output": 2
            })
        };
        let proj = self.template_to_project(&graph).ok()?;
        let sc = self.thumb_scratch.get_or_insert_with(|| {
            let mut s = NodeEditorScreen::new_with_gpu(false);
            s.headless = true;
            s.auto_preview = false;
            s.welcome_open = false;
            Box::new(s)
        });
        sc.apply_project(ctx, &proj, false, false);
        if let Some((_, n)) = sc.state.graph.nodes.iter_mut().find(|(_, n)| n.user_data.template == EditorNodeTemplate::ImageInput) {
            n.user_data.image = Some(src.clone());
        }
        sc.video_current_frame = Some(src);
        sc.current_time = 0.35;
        sc.engine_cache = None;
        sc.reevaluate_scaled(ctx, 1);
        let out = sc.last_result.take()?;
        if out.width < 4 || out.height < 4 {
            return None;
        }
        if std::fs::create_dir_all(thumb_cache_dir()).is_ok() {
            let _ = out.to_rgba_image().save(&cache);
        }
        let image = egui::ColorImage::from_rgba_unmultiplied([out.width as usize, out.height as usize], &out.pixels);
        Some(ctx.load_texture(format!("lib_thumb_{t:?}"), image, egui::TextureOptions::LINEAR))
    }

    /// The library side panel. Returns a template the user double-clicked.
    pub(super) fn library_panel(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) -> Option<EditorNodeTemplate> {
        let mut to_add = None;
        self.lib_thumb_budget = 3;
        egui::Panel::left("shell_library").min_size(250.0).show_inside(ui, |ui| {
            ui.add_space(6.0);
            ui.add(
                egui::TextEdit::singleline(&mut self.library_search)
                    .hint_text("Filter library")
                    .desired_width(f32::INFINITY),
            );
            ui.label(egui::RichText::new("Drag onto the canvas, or double-click to add").small().weak());
            ui.add_space(4.0);
            let search = self.library_search.trim().to_lowercase();
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.custom_section(ctx, ui);
                ui.add_space(6.0);
                for category in NodeCategory::ALL {
                    let members: Vec<EditorNodeTemplate> = EditorNodeTemplate::listed()
                        .filter(|t| t.category() == category)
                        .filter(|t| search.is_empty() || match_score(t.label(), &search).is_some() || t.description().to_lowercase().contains(&search))
                        .collect();
                    if members.is_empty() {
                        continue;
                    }
                    let open = !search.is_empty() || !self.lib_collapsed.contains(&category);
                    // Category header row.
                    let hdr = ui
                        .horizontal(|ui| {
                            let chev = if open { "v" } else { ">" };
                            ui.label(egui::RichText::new(chev).monospace().weak());
                            let (r, _) = ui.allocate_exact_size(egui::vec2(9.0, 9.0), egui::Sense::hover());
                            ui.painter().rect_filled(r, egui::CornerRadius::same(2), category_color(category, self.theme));
                            ui.label(egui::RichText::new(category.label()).strong());
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.label(egui::RichText::new(members.len().to_string()).monospace().small().weak());
                            });
                        })
                        .response;
                    if ui.interact(hdr.rect, egui::Id::new(("lib_cat", category)), egui::Sense::click()).clicked() && search.is_empty() {
                        if open {
                            self.lib_collapsed.insert(category);
                        } else {
                            self.lib_collapsed.remove(&category);
                        }
                    }
                    if !open {
                        continue;
                    }
                    let col_w = ((ui.available_width() - 8.0) / 2.0).max(80.0);
                    for pair in members.chunks(2) {
                        ui.horizontal(|ui| {
                            for &t in pair {
                                let thumb = self.library_thumb(ctx, t);
                                let resp = ui.dnd_drag_source(egui::Id::new(("lib_tile", t)), t, |ui| {
                                    self.library_tile(ui, t, thumb.as_ref(), col_w);
                                });
                                let r = resp.response.interact(egui::Sense::click()).on_hover_text(t.description());
                                if r.double_clicked() {
                                    to_add = Some(t);
                                }
                            }
                        });
                        ui.add_space(4.0);
                    }
                    ui.add_space(6.0);
                }
            });
        });
        if self.lib_thumb_budget == 0 {
            ctx.request_repaint();
        }
        to_add
    }

    fn library_tile(&self, ui: &mut egui::Ui, t: EditorNodeTemplate, thumb: Option<&egui::TextureHandle>, w: f32) {
        let h_img = w * 0.62;
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(w, h_img + 34.0), egui::Sense::hover());
        let p = ui.painter_at(rect);
        let visuals = ui.visuals();
        let bg = visuals.faint_bg_color;
        let accent = visuals.selection.bg_fill;
        p.rect_filled(rect, egui::CornerRadius::same(6), bg);
        let img_rect = egui::Rect::from_min_size(rect.min, egui::vec2(w, h_img));
        match thumb {
            Some(tex) => {
                // Cover-crop the thumbnail into the tile.
                let s = tex.size_vec2();
                let (sx, sy) = (w / s.x.max(1.0), h_img / s.y.max(1.0));
                let k = sx.max(sy);
                let (uw, uh) = (w / (s.x * k), h_img / (s.y * k));
                let uv = egui::Rect::from_min_max(egui::pos2((1.0 - uw) / 2.0, (1.0 - uh) / 2.0), egui::pos2((1.0 + uw) / 2.0, (1.0 + uh) / 2.0));
                p.image(tex.id(), img_rect, uv, egui::Color32::WHITE);
            }
            None => {
                let c = category_color(t.category(), self.theme);
                p.rect_filled(img_rect, egui::CornerRadius::same(6), c.gamma_multiply(0.35));
                let glyph = match t.ports().1.first().copied() {
                    Some("modulation") => "~",
                    Some("palette") => "P",
                    Some("pattern") => "#",
                    _ => "*",
                };
                p.text(img_rect.center(), egui::Align2::CENTER_CENTER, glyph, egui::FontId::proportional(22.0), c);
            }
        }
        // Category stripe + name.
        p.rect_filled(
            egui::Rect::from_min_size(egui::pos2(rect.left(), rect.top() + h_img), egui::vec2(w, 2.0)),
            egui::CornerRadius::ZERO,
            category_color(t.category(), self.theme),
        );
        let name = t.label();
        let name: String = if name.chars().count() > 22 { name.chars().take(20).collect::<String>() + "..." } else { name.to_owned() };
        p.text(
            egui::pos2(rect.left() + 6.0, rect.top() + h_img + 6.0),
            egui::Align2::LEFT_TOP,
            name,
            egui::FontId::proportional(12.0),
            visuals.strong_text_color(),
        );
        let sub: String = t.description().chars().take(30).collect();
        p.text(
            egui::pos2(rect.left() + 6.0, rect.top() + h_img + 20.0),
            egui::Align2::LEFT_TOP,
            sub,
            egui::FontId::proportional(9.5),
            visuals.weak_text_color(),
        );
        if resp.hovered() {
            p.rect_stroke(rect, egui::CornerRadius::same(6), egui::Stroke::new(1.0_f32, accent), egui::StrokeKind::Inside);
        }
    }

    // ------------------------------------------------------------------
    // Timeline (per-setting tracks)
    // ------------------------------------------------------------------

    fn timeline_frames_fps(&self) -> (usize, f32) {
        match &self.video_session {
            Some(v) => (v.frames.len().max(1), crate::video::fps_value(&v.fps) as f32),
            None => (self.anim_frames.max(2) as usize, self.anim_fps.max(1.0)),
        }
    }

    fn timeline_pos(&self) -> f32 {
        match &self.video_session {
            Some(v) if v.frames.len() > 1 => self.video_frame as f32 / (v.frames.len() - 1) as f32,
            _ => self.current_time.clamp(0.0, 1.0),
        }
    }

    fn beats(&mut self) -> Vec<f32> {
        let Some((_, env)) = &self.soundtrack else { return Vec::new() };
        let key = (env.duration.to_bits() as u64) << 32 | env.bands[0].len() as u64;
        if self.beat_cache.as_ref().map(|(k, _)| *k) != Some(key) {
            let b = dither_core::dither::audio::detect_beats(env, dither_core::dither::audio::AudioBand::Bass, 1.3, 0.2);
            self.beat_cache = Some((key, b));
        }
        self.beat_cache.as_ref().map(|(_, b)| b.clone()).unwrap_or_default()
    }

    pub(super) fn timeline_panel(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let mut scrub_to: Option<f32> = None;
        let mut cmds: Vec<Cmd> = Vec::new();
        let (frames, fps) = self.timeline_frames_fps();
        let duration = match &self.soundtrack {
            Some((_, env)) if self.video_session.is_none() => env.duration.max(frames as f32 / fps),
            _ => frames as f32 / fps,
        };
        let beats = self.beats();
        let pos = self.timeline_pos();
        egui::Panel::bottom("shell_timeline").show_inside(ui, |ui| {
            // Transport bar.
            ui.horizontal(|ui| {
                if ui.small_button("|<").on_hover_text("Go to start").clicked() {
                    cmds.push(Cmd::GoToStart);
                }
                let play = if self.playing { "Pause" } else { "Play" };
                let accent = ui.visuals().selection.bg_fill;
                if ui
                    .add(egui::Button::new(egui::RichText::new(play).color(egui::Color32::WHITE)).fill(accent))
                    .on_hover_text("Shift+Space")
                    .clicked()
                {
                    cmds.push(Cmd::Play);
                }
                ui.toggle_value(&mut self.play_loop, "Loop");
                let secs = pos * duration;
                let frame = (pos * (frames.saturating_sub(1)) as f32).round() as usize;
                ui.label(
                    egui::RichText::new(format!(
                        "{:02}:{:02}:{:02}",
                        (secs / 60.0) as u32,
                        (secs % 60.0) as u32,
                        frame % (fps.round().max(1.0) as usize)
                    ))
                    .monospace()
                    .size(15.0),
                );
                ui.label(
                    egui::RichText::new(format!("frame {} / {}  ·  {:.3} fps", frame + 1, frames, fps))
                        .monospace()
                        .small()
                        .weak(),
                );
                if self.video_session.is_none() {
                    ui.add(egui::DragValue::new(&mut self.anim_frames).range(2..=3000).prefix("frames "));
                    ui.add(egui::DragValue::new(&mut self.anim_fps).range(1.0..=120.0).speed(0.5).prefix("fps "));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if let Some((n, t)) = self.prerender {
                        ui.add(egui::ProgressBar::new(n as f32 / t.max(1) as f32).text(format!("pre-render {n}/{t}")).desired_width(150.0));
                    } else if ui.small_button("Pre-render").clicked() {
                        cmds.push(Cmd::PreRender);
                    }
                    if ui.toggle_value(&mut self.play_cache_on, "Cache").changed() && !self.play_cache_on {
                        self.play_cache.clear();
                    }
                    if self.playing {
                        ui.label(egui::RichText::new(format!("{:.0} fps", self.play_fps)).monospace().small().weak());
                    }
                });
            });

            // Tracks.
            struct Track {
                label: String,
                value: String,
                color: egui::Color32,
                kind: u8, // 0 group header, 1 source, 2 audio, 3 driver
                node: Option<ene::NodeId>,
                driver: usize,
            }
            let mut tracks: Vec<Track> = Vec::new();
            let src_label = match &self.video_input_path {
                Some(p) => p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                None => "Still image".to_owned(),
            };
            tracks.push(Track { label: "Source".into(), value: src_label, color: category_color(NodeCategory::Sources, self.theme), kind: 1, node: None, driver: 0 });
            if let Some((p, _)) = &self.soundtrack {
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                tracks.push(Track { label: "Soundtrack".into(), value: format!("{} beats · {name}", beats.len()), color: egui::Color32::from_rgb(240, 181, 74), kind: 2, node: None, driver: 0 });
            }
            for (id, n) in self.state.graph.nodes.iter() {
                if n.user_data.drivers.is_empty() {
                    continue;
                }
                let t = n.user_data.template;
                let c = category_color(t.category(), self.theme);
                tracks.push(Track { label: t.label().to_owned(), value: String::new(), color: c, kind: 0, node: Some(id), driver: 0 });
                for (k, d) in n.user_data.drivers.iter().enumerate() {
                    let v = if !d.expr.trim().is_empty() {
                        "formula".to_owned()
                    } else if d.keys.is_empty() {
                        "modulated".to_owned()
                    } else {
                        format!("{:.2}", interp_keys(&d.keys, self.current_time, d.ease))
                    };
                    tracks.push(Track { label: pretty_field_for(t, &d.field), value: v, color: c, kind: 3, node: Some(id), driver: k });
                }
            }
            if tracks.len() == 1 {
                tracks.push(Track {
                    label: "Animate any setting".into(),
                    value: String::new(),
                    color: ui.visuals().weak_text_color(),
                    kind: 0,
                    node: None,
                    driver: 0,
                });
            }
            let row_h = 24.0;
            let label_w = 210.0;
            let height = (tracks.len() as f32 * row_h + 18.0).min(190.0);
            egui::ScrollArea::vertical().max_height(height).auto_shrink([false, true]).show(ui, |ui| {
                let total_h = tracks.len() as f32 * row_h + 14.0;
                let (area, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), total_h), egui::Sense::click_and_drag());
                let painter = ui.painter_at(area);
                let vis = ui.visuals().clone();
                let lanes = egui::Rect::from_min_max(egui::pos2(area.left() + label_w, area.top() + 14.0), area.max);
                let x_of = |t: f32| lanes.left() + t.clamp(0.0, 1.0) * lanes.width();
                // Ruler.
                let ticks = 10;
                for i in 0..=ticks {
                    let t = i as f32 / ticks as f32;
                    let x = x_of(t);
                    painter.line_segment([egui::pos2(x, area.top() + 9.0), egui::pos2(x, area.top() + 14.0)], egui::Stroke::new(1.0_f32, vis.weak_text_color()));
                    painter.text(
                        egui::pos2(x + 2.0, area.top()),
                        egui::Align2::LEFT_TOP,
                        format!("{:.1}s", t * duration),
                        egui::FontId::monospace(9.0),
                        vis.weak_text_color(),
                    );
                }
                for (i, tr) in tracks.iter().enumerate() {
                    let y0 = lanes.top() + i as f32 * row_h;
                    let row = egui::Rect::from_min_size(egui::pos2(area.left(), y0), egui::vec2(area.width(), row_h));
                    let lane = egui::Rect::from_min_max(egui::pos2(lanes.left(), y0 + 3.0), egui::pos2(lanes.right(), y0 + row_h - 3.0));
                    if tr.kind == 0 {
                        painter.rect_filled(row, egui::CornerRadius::ZERO, vis.faint_bg_color);
                    }
                    painter.line_segment([egui::pos2(area.left(), row.bottom()), egui::pos2(area.right(), row.bottom())], egui::Stroke::new(1.0_f32, vis.widgets.noninteractive.bg_stroke.color));
                    // Label column.
                    let indent = if tr.kind == 3 { 14.0 } else { 6.0 };
                    painter.rect_filled(
                        egui::Rect::from_min_size(egui::pos2(area.left() + indent - 4.0, y0 + 5.0), egui::vec2(3.0, row_h - 10.0)),
                        egui::CornerRadius::same(1),
                        tr.color,
                    );
                    // Name on the left, value on the right; the value gets
                    // whatever room the name leaves and is cut short with
                    // "..." so the two never overlap.
                    let col_left = area.left() + indent + 2.0;
                    let col_right = area.left() + label_w - 6.0;
                    let lab: String = tr.label.chars().take(24).collect();
                    let name = painter.layout_no_wrap(
                        lab,
                        egui::FontId::proportional(12.0),
                        if tr.kind == 0 { vis.strong_text_color() } else { vis.text_color() },
                    );
                    let name_w = name.size().x;
                    painter.galley(egui::pos2(col_left, row.center().y - name.size().y / 2.0), name, vis.text_color());
                    let room = col_right - (col_left + name_w + 10.0);
                    if !tr.value.is_empty() && room > 12.0 {
                        let font = egui::FontId::monospace(10.0);
                        let mut text: String = tr.value.clone();
                        let mut g = painter.layout_no_wrap(text.clone(), font.clone(), vis.weak_text_color());
                        while g.size().x > room && text.chars().count() > 1 {
                            let n = text.chars().count();
                            text = text.chars().take(n.saturating_sub(2)).collect::<String>();
                            g = painter.layout_no_wrap(format!("{}...", text.trim_end()), font.clone(), vis.weak_text_color());
                        }
                        if g.size().x <= room {
                            painter.galley(egui::pos2(col_right - g.size().x, row.center().y - g.size().y / 2.0), g, vis.weak_text_color());
                        }
                    }
                    if tr.kind == 0 && tr.node.is_none() {
                        // The empty-timeline hint goes in the lane, where there's room.
                        painter.text(
                            egui::pos2(lanes.left() + 8.0, row.center().y),
                            egui::Align2::LEFT_CENTER,
                            "Right-click a node > Animate & randomise, then Key here to add a track.",
                            egui::FontId::proportional(11.0),
                            vis.weak_text_color(),
                        );
                    }
                    match tr.kind {
                        1 => {
                            painter.rect_filled(lane, egui::CornerRadius::same(4), tr.color.gamma_multiply(0.25));
                            painter.rect_stroke(lane, egui::CornerRadius::same(4), egui::Stroke::new(1.0_f32, tr.color), egui::StrokeKind::Inside);
                            // Frame ticks.
                            let step = ((frames as f32 / (lane.width() / 6.0)).ceil() as usize).max(1);
                            for f in (0..frames).step_by(step) {
                                let x = x_of(f as f32 / (frames.max(2) - 1) as f32);
                                painter.line_segment([egui::pos2(x, lane.bottom() - 4.0), egui::pos2(x, lane.bottom())], egui::Stroke::new(1.0_f32, tr.color.gamma_multiply(0.6)));
                            }
                        }
                        2 => {
                            if let Some((_, env)) = &self.soundtrack {
                                let data = env.band(dither_core::dither::audio::AudioBand::Level);
                                if !data.is_empty() {
                                    let cols = lane.width().max(1.0) as usize;
                                    for c in 0..cols {
                                        let idx = c * data.len() / cols;
                                        let v = data[idx].clamp(0.0, 1.0) * lane.height() * 0.5;
                                        let x = lane.left() + c as f32;
                                        painter.line_segment(
                                            [egui::pos2(x, lane.center().y - v), egui::pos2(x, lane.center().y + v)],
                                            egui::Stroke::new(1.0_f32, tr.color.gamma_multiply(0.45)),
                                        );
                                    }
                                }
                            }
                            for b in &beats {
                                let x = x_of(*b / duration.max(0.001));
                                painter.line_segment([egui::pos2(x, lane.top()), egui::pos2(x, lane.bottom())], egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(255, 107, 107)));
                            }
                        }
                        3 => {
                            let Some(nid) = tr.node else { continue };
                            let Some(n) = self.state.graph.nodes.get(nid) else { continue };
                            let Some(d) = n.user_data.drivers.get(tr.driver) else { continue };
                            if d.keys.is_empty() {
                                // Driven by a modulation source: dashed line.
                                let mut x = lane.left();
                                while x < lane.right() {
                                    painter.line_segment(
                                        [egui::pos2(x, lane.center().y), egui::pos2((x + 5.0).min(lane.right()), lane.center().y)],
                                        egui::Stroke::new(1.5_f32, tr.color),
                                    );
                                    x += 10.0;
                                }
                            } else {
                                let (lo, hi) = d.keys.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), (_, v)| (a.min(*v), b.max(*v)));
                                let span = (hi - lo).max(1e-4);
                                let y_of = |v: f32| lane.bottom() - 2.0 - (v - lo) / span * (lane.height() - 4.0);
                                let n_pts = (lane.width() / 3.0) as usize;
                                let pts: Vec<egui::Pos2> = (0..=n_pts)
                                    .map(|k| {
                                        let t = k as f32 / n_pts.max(1) as f32;
                                        egui::pos2(x_of(t), y_of(interp_keys(&d.keys, t, d.ease)))
                                    })
                                    .collect();
                                painter.add(egui::Shape::line(pts, egui::Stroke::new(1.5_f32, tr.color)));
                                for (ki, (kt, kv)) in d.keys.iter().enumerate() {
                                    let c = egui::pos2(x_of(*kt), y_of(*kv).clamp(lane.top() + 4.0, lane.bottom() - 4.0));
                                    let dragging = self.tl_drag_key == Some((nid, tr.driver, ki));
                                    let fill = if dragging { vis.selection.bg_fill } else { vis.strong_text_color() };
                                    let s = 4.5;
                                    painter.add(egui::Shape::convex_polygon(
                                        vec![c + egui::vec2(0.0, -s), c + egui::vec2(s, 0.0), c + egui::vec2(0.0, s), c + egui::vec2(-s, 0.0)],
                                        fill,
                                        egui::Stroke::new(1.0_f32, egui::Color32::BLACK),
                                    ));
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // Playhead.
                let px = x_of(pos);
                let accent = vis.selection.bg_fill;
                painter.line_segment([egui::pos2(px, area.top()), egui::pos2(px, area.bottom())], egui::Stroke::new(1.5_f32, accent));
                painter.add(egui::Shape::convex_polygon(
                    vec![egui::pos2(px - 5.0, area.top()), egui::pos2(px + 5.0, area.top()), egui::pos2(px, area.top() + 7.0)],
                    accent,
                    egui::Stroke::NONE,
                ));

                // Interaction: drag a keyframe, else scrub.
                if resp.drag_started() {
                    self.tl_drag_key = None;
                    if let Some(p) = resp.interact_pointer_pos() {
                        'find: for (i, tr) in tracks.iter().enumerate() {
                            if tr.kind != 3 {
                                continue;
                            }
                            let Some(nid) = tr.node else { continue };
                            let Some(d) = self.state.graph.nodes.get(nid).and_then(|n| n.user_data.drivers.get(tr.driver)) else { continue };
                            let y0 = lanes.top() + i as f32 * row_h;
                            if p.y < y0 || p.y > y0 + row_h {
                                continue;
                            }
                            for (ki, (kt, _)) in d.keys.iter().enumerate() {
                                if (x_of(*kt) - p.x).abs() < 7.0 {
                                    self.tl_drag_key = Some((nid, tr.driver, ki));
                                    break 'find;
                                }
                            }
                        }
                    }
                }
                if let Some(p) = resp.interact_pointer_pos() {
                    let t = ((p.x - lanes.left()) / lanes.width().max(1.0)).clamp(0.0, 1.0);
                    match self.tl_drag_key {
                        Some((nid, k, ki)) if resp.dragged() => {
                            if let Some(n) = self.state.graph.nodes.get_mut(nid) {
                                if let Some(key) = n.user_data.drivers.get_mut(k).and_then(|d| d.keys.get_mut(ki)) {
                                    key.0 = t;
                                }
                            }
                            self.history_dirty = true;
                            self.pending_reeval = true;
                        }
                        _ => {
                            if (resp.clicked() || resp.dragged()) && p.x >= lanes.left() && self.render_job.is_none() {
                                scrub_to = Some(t);
                            }
                        }
                    }
                }
                if resp.drag_stopped() {
                    if let Some((nid, k, _)) = self.tl_drag_key.take() {
                        if let Some(d) = self.state.graph.nodes.get_mut(nid).and_then(|n| n.user_data.drivers.get_mut(k)) {
                            d.keys.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                        }
                    }
                }
            });
        });
        if let Some(t) = scrub_to {
            match self.video_session.as_ref().map(|v| v.frames.len()) {
                Some(n) if n > 1 => {
                    let idx = (t * (n - 1) as f32).round() as usize;
                    if idx != self.video_frame {
                        self.set_working_frame(ctx, idx);
                    }
                }
                _ => {
                    self.current_time = t;
                    self.reevaluate(ctx);
                }
            }
        }
        for c in cmds {
            self.run_cmd(ctx, c);
        }
    }

    // ------------------------------------------------------------------
    // Wires
    // ------------------------------------------------------------------

    /// Paint the graph's wires: type colours, a soft glow plus moving
    /// perforations on wires touching the selection. Needs the patched
    /// node-editor library (scripts/setup_node_editor_fork.sh), which hands
    /// us the wire list plus a reserved slot *under* the nodes instead of
    /// drawing its own; without the patch the library's plain wires show
    /// and this does nothing.
    pub(super) fn paint_wires(&mut self, ctx: &egui::Context) {
        type WireList = std::sync::Arc<Vec<(egui::Pos2, egui::Pos2, egui::Color32, ene::InputId, ene::OutputId)>>;
        type WireFrame = (egui::LayerId, egui::layers::ShapeIdx, egui::Rect, f32, WireList);
        let wid = egui::Id::new("ene_wire_frame");
        let Some((layer, slot, clip, zoom, wires)) = ctx.data(|d| d.get_temp::<WireFrame>(wid)) else {
            return;
        };
        ctx.data_mut(|d| d.remove::<WireFrame>(wid));
        let sel: std::collections::HashSet<ene::NodeId> = self.state.selected_nodes.iter().copied().collect();
        let accent = ctx.global_style().visuals.selection.stroke.color;
        let time = ctx.input(|i| i.time) as f32;
        let mut animating = false;
        // Frames go first so they sit under the wires and nodes.
        let mut shapes: Vec<egui::Shape> = self.frame_shapes(ctx, layer, clip);
        for (src, dst, color, input, output) in wires.iter() {
            let a = self.state.graph.outputs.get(*output).map(|o| o.node);
            let b = self.state.graph.inputs.get(*input).map(|i| i.node);
            let hot = a.is_some_and(|n| sel.contains(&n)) || b.is_some_and(|n| sel.contains(&n));
            let k = ((dst.x - src.x) * 0.5).max(30.0 * zoom);
            let pts = [*src, *src + egui::vec2(k, 0.0), *dst - egui::vec2(k, 0.0), *dst];
            let n = 48;
            let curve: Vec<egui::Pos2> = (0..=n)
                .map(|i| {
                    let t = i as f32 / n as f32;
                    let u = 1.0 - t;
                    let w = [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t];
                    egui::pos2(
                        pts.iter().zip(w).map(|(p, w)| p.x * w).sum(),
                        pts.iter().zip(w).map(|(p, w)| p.y * w).sum(),
                    )
                })
                .collect();
            let width = 2.4 * zoom;
            if hot {
                // Soft glow in the accent colour.
                for (wmul, alpha) in [(5.0, 0.10), (3.2, 0.18), (2.0, 0.30)] {
                    shapes.push(egui::Shape::line(curve.clone(), egui::Stroke::new(width * wmul, accent.gamma_multiply(alpha))));
                }
            }
            if hot && self.wire_anim {
                // Perforated line drifting from output to input.
                animating = true;
                let (on, off) = (7.0 * zoom, 5.0 * zoom);
                let period = on + off;
                let mut acc = -(time * 28.0 * zoom).rem_euclid(period);
                for seg in curve.windows(2) {
                    let len = seg[0].distance(seg[1]);
                    if len <= 0.0 {
                        continue;
                    }
                    let mut s = 0.0;
                    while s < len {
                        let phase = (acc + s).rem_euclid(period);
                        let step = if phase < on { (on - phase).min(len - s) } else { (period - phase).min(len - s) };
                        if phase < on {
                            let p0 = seg[0] + (seg[1] - seg[0]) * (s / len);
                            let p1 = seg[0] + (seg[1] - seg[0]) * ((s + step) / len);
                            shapes.push(egui::Shape::line_segment([p0, p1], egui::Stroke::new(width * 1.15, *color)));
                        }
                        s += step.max(0.01);
                    }
                    acc += len;
                }
            } else {
                shapes.push(egui::Shape::line(curve, egui::Stroke::new(if hot { width * 1.15 } else { width }, *color)));
            }
        }
        egui::Painter::new(ctx.clone(), layer, clip).set(slot, egui::Shape::Vec(shapes));
        if animating {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }
}

/// Where library previews are cached (one folder per app version).
fn thumb_cache_dir() -> PathBuf {
    user_templates_dir().join("cache").join(format!("thumbs-{}", env!("CARGO_PKG_VERSION")))
}
