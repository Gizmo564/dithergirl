//! Help menu and its windows: keyboard shortcuts, user guide, node
//! reference, system check and About. Kept out of node_editor.rs so the
//! main file stays about editing and evaluation.

use super::{EditorNodeTemplate, NodeCategory, NodeEditorScreen};
use crate::brand;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum HelpPage {
    Shortcuts,
    Guide,
    Nodes,
    System,
    About,
}

/// (keys, action) grouped by section. Kept in one table so the menu, the
/// cheat sheet and the guide never disagree.
const SHORTCUTS: &[(&str, &[(&str, &str)])] = &[
    (
        "Graph",
        &[
            ("Space / Shift+A", "Add a node at the cursor"),
            ("Delete / Backspace", "Delete selected nodes"),
            ("Cmd+D", "Duplicate selected nodes"),
            ("Cmd+G / Cmd+Shift+G", "Group / ungroup selection"),
            ("Esc", "Leave the group you're editing"),
            ("Shift+R", "Randomise the selected nodes' unlocked settings"),
            ("Left / Right", "Previous / next algorithm on the selected node"),
            ("Cmd+Z / Cmd+Shift+Z", "Undo / redo"),
            ("Right-click a node", "Node menu: presets, effect mask, apply to, bypass, frame, explain"),
            ("Right-click empty canvas", "Add a node there"),
            ("\\", "Flip between the A and B snapshots (Graph > Store as A / B)"),
        ],
    ),
    (
        "View",
        &[
            ("F", "Fit all nodes in view"),
            ("1 / 3", "Toggle the library / preview panel"),
            ("P", "Preview the selected node"),
            ("Shift+P", "Compare the selected node with a wipe"),
        ],
    ),
    (
        "Playback",
        &[
            ("Shift+Space", "Play / pause"),
            ("Shift+1..9", "Performance mode: save scene"),
            ("1..9", "Performance mode: recall scene"),
        ],
    ),
    (
        "Help",
        &[("F1", "User guide"), ("Shift+F1", "Explain the selected node"), ("?", "This cheat sheet")],
    ),
];

const GUIDE: &[(&str, &str)] = &[
    (
        "The idea",
        "Everything is a graph of nodes. Pictures flow left to right along wires; each node changes the picture \
         or makes a new one. The Image Output node you preview (P) is what gets exported.",
    ),
    (
        "Start fast",
        "Open a picture or video, then pick a look from Templates. Every template is an ordinary graph: \
         click any node to see and change its settings.",
    ),
    (
        "Adding and wiring",
        "Space (or right-click) opens the node finder. Drag from an output dot to an input dot to wire. \
         Dot colours show the data type: image, modulation, palette, trigger.",
    ),
    (
        "Masks",
        "Masks have their own wire type (light grey). Right-click any effect node > Add effect mask to give \
         it an 'effect mask' input: the effect only shows where the mask is white (invert, feather and amount \
         appear on the node). Right-click > Apply to runs an effect on one part of the colour only (brightness, \
         colour, hue, one channel...). Turn any \
         picture into a mask with Luma Mask (white = effect, black = none); or use Shape Mask, Paint Mask or \
         Key Mask (hue / saturation / channel), and combine or refine masks with Mask Math. Mask Merge joins \
         two whole chains by a mask.",
    ),
    (
        "Animation",
        "LFO, Beat Pulse, Controller (MIDI/OSC) and Image Stats output values that can drive any setting \
         (right-click a node > Animate & randomise). A driver can also be a typed formula such as \
         sin(t*6.28)*0.5+0.5, where t is the timeline (0..1), x is seconds, y is the frame number, and \
         level, bass, mid, treble and beat follow the soundtrack (Pixel Script has these too). \
         Keyframes work the same way. Shift+Space plays.",
    ),
    (
        "Presets, groups and Custom",
        "Right-click a node > Save preset keeps its settings; File > Save Selection as Group keeps several \
         nodes. Both appear in the library's Custom section (double-click to add, right-click to export or \
         delete) and can be shared as files with Import.",
    ),
    (
        "Tidying",
        "Reroute dots (Utility) bend wires without changing anything. Right-click a node > Put in a frame \
         draws a labelled box behind the selection; right-click the frame to rename, recolour or remove it.",
    ),
    (
        "Video",
        "Load a clip in the Video panel, set start/end, then Render. Rendering runs in the background, \
         so you can keep working. Pre-render caches a range for smooth playback. File > Load Video as Proxy \
         edits on a half or quarter size copy (the render still uses the original). File > Render Queue \
         lines up several renders, each with the graph as it was when queued.",
    ),
    (
        "Live",
        "Live Camera input plus Performance mode gives a full-screen output for a projector. \
         Save up to nine scenes and switch between them with the number keys.",
    ),
    (
        "Export",
        "Images (PNG/JPEG), SVG, plotter SVG, 3D LUT (.cube), animated GIF, image sequences and video \
         (MP4, ProRes with alpha).",
    ),
    (
        "Speed",
        "Turn on GPU in Settings. Preview resolution is automatic while you drag; exports always render \
         at full size.",
    ),
];

impl NodeEditorScreen {
    /// Items for the toolbar's Help menu.
    pub(super) fn help_menu(&mut self, ui: &mut egui::Ui) {
        let pick = |ui: &mut egui::Ui, label: &str, keys: &str| {
            let b = egui::Button::new(label).shortcut_text(keys);
            ui.add(b).clicked()
        };
        if pick(ui, "Keyboard shortcuts", "?") {
            self.help_page = Some(HelpPage::Shortcuts);
            ui.close();
        }
        if pick(ui, "User guide", "F1") {
            self.help_page = Some(HelpPage::Guide);
            ui.close();
        }
        if pick(ui, "Node reference", "") {
            self.help_search.clear();
            self.help_page = Some(HelpPage::Nodes);
            ui.close();
        }
        if pick(ui, "Explain selected node", "Shift+F1") {
            self.explain_selected();
            ui.close();
        }
        ui.separator();
        if pick(ui, "Show welcome screen", "") {
            self.welcome_open = true;
            ui.close();
        }
        if !brand::DOCS_URL.is_empty() && pick(ui, "Online documentation", "") {
            self.open_or_report(brand::DOCS_URL);
            ui.close();
        }
        ui.separator();
        if pick(ui, "System check", "") {
            self.help_syscheck = None;
            self.help_page = Some(HelpPage::System);
            ui.close();
        }
        if pick(ui, "Open settings folder", "") {
            let dir = super::user_templates_dir();
            let _ = std::fs::create_dir_all(&dir);
            self.open_or_report(&dir.to_string_lossy());
            ui.close();
        }
        if pick(ui, "Copy diagnostics", "") {
            let text = self.diagnostics();
            ui.ctx().copy_text(text);
            self.status = "Diagnostics copied to the clipboard.".to_owned();
            ui.close();
        }
        if !brand::SUPPORT_URL.is_empty() && pick(ui, "Report an issue...", "") {
            ui.ctx().copy_text(self.diagnostics());
            self.open_or_report(brand::SUPPORT_URL);
            self.status = "Diagnostics copied -- paste them into the issue.".to_owned();
            ui.close();
        }
        ui.separator();
        if pick(ui, &format!("About {}", brand::APP_NAME), "") {
            self.help_page = Some(HelpPage::About);
            ui.close();
        }
    }

    /// F1 / Shift+F1 / ? keys.
    pub(super) fn help_shortcuts(&mut self, ctx: &egui::Context) {
        let (f1, sf1, q) = ctx.input_mut(|i| {
            let sf1 = i.consume_key(egui::Modifiers::SHIFT, egui::Key::F1);
            let f1 = !sf1 && i.consume_key(egui::Modifiers::NONE, egui::Key::F1);
            let q = i.consume_key(egui::Modifiers::SHIFT, egui::Key::Questionmark)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::Questionmark);
            (f1, sf1, q)
        });
        if f1 {
            self.help_page = Some(HelpPage::Guide);
        }
        if sf1 {
            self.explain_selected();
        }
        if q {
            self.help_page = if self.help_page == Some(HelpPage::Shortcuts) { None } else { Some(HelpPage::Shortcuts) };
        }
    }

    pub(super) fn explain_selected(&mut self) {
        let sel = self.selected_existing().into_iter().next();
        match sel.and_then(|id| self.state.graph.nodes.get(id)) {
            Some(n) => {
                self.help_search = n.user_data.template.label().to_owned();
                self.help_page = Some(HelpPage::Nodes);
            }
            None => self.status = "Select a node first (Shift+F1 explains it).".to_owned(),
        }
    }

    fn open_or_report(&mut self, target: &str) {
        if let Err(e) = brand::open_external(target) {
            self.status = e;
        }
    }

    fn diagnostics(&self) -> String {
        let ffmpeg = crate::video::tool_path("ffmpeg");
        format!(
            "{} {}\nOS: {} {}\nGPU: {}\nffmpeg: {}\nNodes in graph: {}\n",
            brand::APP_NAME,
            brand::VERSION,
            std::env::consts::OS,
            std::env::consts::ARCH,
            match (&self.gpu, self.gpu_enabled) {
                (Some(g), true) => format!("{} (on)", g.adapter_name),
                (Some(g), false) => format!("{} (off in Settings)", g.adapter_name),
                (None, _) => "not available / off".to_owned(),
            },
            ffmpeg.display(),
            self.state.graph.nodes.len(),
        )
    }

    /// Run the (slow-ish) checks once per opening of the System window.
    fn run_system_check(&self) -> String {
        let mut out = String::new();
        for tool in ["ffmpeg", "ffprobe"] {
            let path = crate::video::tool_path(tool);
            let ok = crate::video::tool_cmd(tool)
                .arg("-version")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").to_owned());
            match ok {
                Some(v) => out.push_str(&format!("OK  {tool}: {v}\n     {}\n", path.display())),
                None => out.push_str(&format!(
                    "!!  {tool} not found or blocked ({}). Video needs it: put it in vendor/ or install with Homebrew. \
                     If macOS blocked it, allow it in System Settings > Privacy & Security.\n",
                    path.display()
                )),
            }
        }
        match (&self.gpu, self.gpu_enabled) {
            (Some(g), true) => out.push_str(&format!("OK  GPU: {}\n", g.adapter_name)),
            (Some(g), false) => out.push_str(&format!("--  GPU available ({}) but turned off in Settings\n", g.adapter_name)),
            (None, _) => out.push_str("--  GPU not in use: everything runs on the CPU (slower, same results)\n"),
        }
        let dir = super::user_templates_dir();
        let writable = std::fs::create_dir_all(&dir).is_ok() && {
            let probe = dir.join(".write_test");
            let ok = std::fs::write(&probe, b"ok").is_ok();
            let _ = std::fs::remove_file(probe);
            ok
        };
        out.push_str(&format!(
            "{}  Settings folder: {}\n",
            if writable { "OK" } else { "!!" },
            dir.display()
        ));
        out.push_str("--  Camera: macOS asks for permission the first time a Live Camera node starts.\n");
        out
    }

    /// Draw whichever Help window is open.
    pub(super) fn help_window(&mut self, ctx: &egui::Context) {
        let Some(page) = self.help_page else { return };
        let mut open = true;
        let title = match page {
            HelpPage::Shortcuts => "Keyboard shortcuts".to_owned(),
            HelpPage::Guide => "User guide".to_owned(),
            HelpPage::Nodes => "Node reference".to_owned(),
            HelpPage::System => "System check".to_owned(),
            HelpPage::About => format!("About {}", brand::APP_NAME),
        };
        if page == HelpPage::System && self.help_syscheck.is_none() {
            self.help_syscheck = Some(self.run_system_check());
        }
        let mut copy_diag = false;
        egui::Window::new(title)
            .id(egui::Id::new("help_window"))
            .open(&mut open)
            .collapsible(false)
            .default_width(460.0)
            .default_height(480.0)
            .show(ctx, |ui| match page {
                HelpPage::Shortcuts => {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        for (section, rows) in SHORTCUTS {
                            ui.label(egui::RichText::new(*section).strong());
                            egui::Grid::new(("shortcuts", *section)).num_columns(2).spacing([18.0, 4.0]).show(ui, |ui| {
                                for (keys, what) in rows.iter() {
                                    ui.label(egui::RichText::new(*keys).monospace());
                                    ui.label(*what);
                                    ui.end_row();
                                }
                            });
                            ui.add_space(8.0);
                        }
                    });
                }
                HelpPage::Guide => {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        for (head, body) in GUIDE {
                            ui.label(egui::RichText::new(*head).strong());
                            ui.label(*body);
                            ui.add_space(8.0);
                        }
                        if ui.link("Keyboard shortcuts").clicked() {
                            self.help_page = Some(HelpPage::Shortcuts);
                        }
                    });
                }
                HelpPage::Nodes => {
                    ui.horizontal(|ui| {
                        ui.label("Search");
                        ui.add(egui::TextEdit::singleline(&mut self.help_search).desired_width(240.0));
                        if !self.help_search.is_empty() && ui.small_button("x").clicked() {
                            self.help_search.clear();
                        }
                    });
                    ui.separator();
                    let q = self.help_search.to_lowercase();
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        for cat in NodeCategory::ALL {
                            let rows: Vec<&EditorNodeTemplate> = EditorNodeTemplate::ALL
                                .iter()
                                .filter(|t| t.category() == cat)
                                .filter(|t| {
                                    q.is_empty()
                                        || t.label().to_lowercase().contains(&q)
                                        || t.description().to_lowercase().contains(&q)
                                })
                                .collect();
                            if rows.is_empty() {
                                continue;
                            }
                            ui.label(egui::RichText::new(cat.label()).strong());
                            for t in rows {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(egui::RichText::new(t.label()).monospace());
                                    ui.label(egui::RichText::new(t.description()).weak());
                                });
                            }
                            ui.add_space(6.0);
                        }
                    });
                }
                HelpPage::System => {
                    ui.label(egui::RichText::new(self.help_syscheck.as_deref().unwrap_or("")).monospace());
                    ui.horizontal(|ui| {
                        if ui.button("Run again").clicked() {
                            self.help_syscheck = None;
                        }
                        if ui.button("Copy diagnostics").clicked() {
                            copy_diag = true;
                        }
                    });
                }
                HelpPage::About => {
                    ui.vertical_centered(|ui| {
                        ui.add_space(6.0);
                        brand::wordmark(ui, 40.0);
                        ui.label(brand::TAGLINE);
                        ui.label(egui::RichText::new(format!("Version {}", brand::VERSION)).weak());
                        if !brand::WEBSITE.is_empty() {
                            ui.hyperlink(brand::WEBSITE);
                        }
                        if !brand::COPYRIGHT.is_empty() {
                            ui.label(egui::RichText::new(brand::COPYRIGHT).small().weak());
                        }
                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new("Video via FFmpeg (LGPL/GPL, ffmpeg.org). UI: egui. GPU: wgpu.")
                                .small()
                                .weak(),
                        );
                    });
                }
            });
        if copy_diag {
            ctx.copy_text(self.diagnostics());
            self.status = "Diagnostics copied to the clipboard.".to_owned();
        }
        if !open {
            self.help_page = None;
        }
    }
}
