use std::path::{Path, PathBuf};

use dither_core::{Buffer, Preset};
use egui::{ColorImage, TextureHandle, TextureOptions};

use crate::node_editor::NodeEditorScreen;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AppMode {
    /// Phase 1: hardcoded preset library.
    Presets,
    /// Phase 3: visual node graph editor.
    NodeEditor,
}

pub struct DitherApp {
    mode: AppMode,
    source_path: Option<PathBuf>,
    source: Option<Buffer>,
    result: Option<Buffer>,
    selected_preset: Option<Preset>,
    source_texture: Option<TextureHandle>,
    result_texture: Option<TextureHandle>,
    status: String,
    node_editor: NodeEditorScreen,
    /// The main window's "Pattern scale" slider -- `1` is native
    /// pixel-scale dithering. Threaded into `NodeEditorScreen::load_preset`,
    /// which turns it into a Downscale/UpscaleNearest node pair around
    /// the preset's algorithm node (see that method's doc comment).
    pattern_scale: u32,
}

impl DitherApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let status = match write_builtin_presets() {
            Ok(dir) => format!("Ready. Built-in presets available in {}", dir.display()),
            Err(e) => format!("Ready. (Could not write presets/ folder: {e})"),
        };

        Self {
            mode: AppMode::Presets,
            source_path: None,
            source: None,
            result: None,
            selected_preset: None,
            source_texture: None,
            result_texture: None,
            status,
            node_editor: NodeEditorScreen::new(),
            pattern_scale: 1,
        }
    }

    fn load_image(&mut self, ctx: &egui::Context, path: PathBuf) {
        match image::open(&path) {
            Ok(img) => {
                let buffer = Buffer::from_dynamic_image(&img);
                self.source_texture = Some(make_texture(ctx, "source", &buffer));
                self.status = format!(
                    "Loaded {} ({}x{})",
                    path.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
                    buffer.width,
                    buffer.height
                );
                self.source = Some(buffer);
                self.source_path = Some(path);
                self.result = None;
                self.result_texture = None;
                self.selected_preset = None;
            }
            Err(e) => {
                self.status = format!("Failed to open image: {e}");
            }
        }
    }

    /// Apply `preset` by seeding the Node Editor's graph with the node
    /// chain that reproduces it (including the current Pattern scale
    /// slider, spliced in as Downscale/UpscaleNearest nodes) and
    /// evaluating that graph -- then reads the result straight back out
    /// of the Node Editor rather than running `dither_core::apply_preset`
    /// separately.
    ///
    /// This is Phase 4's unification: previously Presets mode called
    /// `apply_preset()` directly and *also* called `load_preset()` just
    /// to keep the Node Editor tab in sync, so the same dithering logic
    /// effectively ran twice through two different code paths that could
    /// drift out of sync (e.g. the scale slider only affecting one of
    /// them). Now there's one graph and one evaluation; Presets mode is
    /// just a curated, one-click front end onto it.
    fn apply(&mut self, ctx: &egui::Context, preset: Preset) {
        if let Some(source) = &self.source {
            let source_for_editor = self
                .source_path
                .clone()
                .map(|path| (source.clone(), path));
            self.node_editor
                .load_preset(ctx, preset, source_for_editor, self.pattern_scale);

            if let Some(result) = self.node_editor.last_result() {
                self.result_texture = Some(make_texture(ctx, "result", result));
                self.result = Some(result.clone());
                self.selected_preset = Some(preset);
                self.status = format!("Applied {}", preset.label());
            } else {
                self.result = None;
                self.result_texture = None;
                self.status = "Graph evaluation failed -- see the Node Editor tab for details.".to_owned();
            }
        }
    }

    /// Save the Node Editor's current graph (whatever produced the
    /// current preview, whether that's a preset or a hand-built graph)
    /// as a standalone project file: nodes, positions, parameters,
    /// connections, and the source image's path. See `project.rs`.
    fn save_project(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("untitled.ditherproj.json")
            .add_filter("Dither Project", &["json"])
            .save_file()
        else {
            return;
        };

        match self.node_editor.save_project(&path, self.source_path.clone()) {
            Ok(()) => self.status = format!("Project saved to {}", path.display()),
            Err(e) => self.status = format!("Save failed: {e}"),
        }
    }

    /// Load a project file, replacing the current graph and (if the
    /// project references one) reopening its source image. Switches to
    /// the Node Editor tab, since a loaded project is a graph first and
    /// only incidentally matches a named preset (if at all).
    fn open_project(&mut self, ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Dither Project", &["json"])
            .pick_file()
        else {
            return;
        };

        match self.node_editor.load_project(ctx, &path) {
            Ok(source_image_path) => {
                self.mode = AppMode::NodeEditor;
                self.selected_preset = None;
                self.source_path = source_image_path;
                self.source = self.node_editor.primary_source_image();
                self.source_texture = self.source.as_ref().map(|b| make_texture(ctx, "source", b));

                if let Some(result) = self.node_editor.last_result() {
                    self.result_texture = Some(make_texture(ctx, "result", result));
                    self.result = Some(result.clone());
                }
                self.status = format!("Project loaded from {}", path.display());
            }
            Err(e) => self.status = format!("Open project failed: {e}"),
        }
    }

    /// Full-resolution, non-editable raster export (see planning doc
    /// section 2: "Export" is a one-way flattened output, distinct from
    /// the future "Save Project" path).
    fn export_image(&mut self) {
        let Some(result) = &self.result else {
            self.status = "Nothing to export yet -- apply a preset first.".to_owned();
            return;
        };

        let default_name = self
            .source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| format!("{}_dithered.png", s.to_string_lossy()))
            .unwrap_or_else(|| "dithered.png".to_owned());

        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("PNG", &["png"])
            .add_filter("TIFF", &["tiff", "tif"])
            .add_filter("BMP", &["bmp"])
            .add_filter("JPEG", &["jpg", "jpeg"])
            .save_file()
        {
            match result.to_rgba_image().save(&path) {
                Ok(()) => self.status = format!("Exported to {}", path.display()),
                Err(e) => self.status = format!("Export failed: {e}"),
            }
        }
    }

    /// Export the *definition* of the currently selected preset (not an
    /// image) as a standalone, shareable JSON file -- see
    /// `dither_core::presets` for why this format exists and what it
    /// will grow into.
    fn export_preset_definition(&mut self) {
        let Some(preset) = self.selected_preset else {
            self.status = "Select a preset first to export its definition.".to_owned();
            return;
        };

        let descriptor = preset.to_descriptor();
        let json = match descriptor.to_json_pretty() {
            Ok(j) => j,
            Err(e) => {
                self.status = format!("Could not serialize preset: {e}");
                return;
            }
        };

        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&format!("{}.json", preset.slug()))
            .add_filter("Preset JSON", &["json"])
            .save_file()
        {
            match std::fs::write(&path, json) {
                Ok(()) => self.status = format!("Preset definition exported to {}", path.display()),
                Err(e) => self.status = format!("Export failed: {e}"),
            }
        }
    }
}

fn make_texture(ctx: &egui::Context, name: &str, buffer: &Buffer) -> TextureHandle {
    let image = ColorImage::from_rgba_unmultiplied(
        [buffer.width as usize, buffer.height as usize],
        &buffer.pixels,
    );
    ctx.load_texture(name, image, TextureOptions::LINEAR)
}

/// Where the bundled `presets/` folder lives: next to the running
/// executable in a release build, so it ships alongside the `.app`
/// (per the planning doc decision: presets live in the project folder
/// with the program). Falls back to the crate's own directory when
/// running via `cargo run` in development, since `current_exe()` then
/// points into `target/debug/`, which is still a reasonable place for
/// it during development.
fn presets_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("presets")
}

fn write_builtin_presets() -> std::io::Result<PathBuf> {
    let dir = presets_dir();
    std::fs::create_dir_all(&dir)?;

    for preset in Preset::ALL {
        let path = dir.join(format!("{}.json", preset.slug()));
        if path.exists() {
            continue;
        }
        let json = preset
            .to_descriptor()
            .to_json_pretty()
            .unwrap_or_default();
        std::fs::write(path, json)?;
    }

    Ok(dir)
}

impl eframe::App for DitherApp {
    // eframe 0.34 renamed the App trait's per-frame entry point from
    // `update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame)`
    // to `ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame)`.
    // We still want `&egui::Context` for texture loading etc., which is
    // just `ui.ctx()` cloned once at the top.
    fn ui(&mut self, top_ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = top_ui.ctx().clone();
        let ctx = &ctx;

        egui::Panel::top("top").show_inside(top_ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.mode, AppMode::Presets, "Presets");
                ui.selectable_value(&mut self.mode, AppMode::NodeEditor, "Node Editor");
                ui.separator();

                if self.mode == AppMode::Presets {
                    if ui.button("Open Image...").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Images", &["png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"])
                            .pick_file()
                        {
                            self.load_image(ctx, path);
                        }
                    }

                    ui.add_enabled_ui(self.result.is_some(), |ui| {
                        if ui.button("Export Image...").clicked() {
                            self.export_image();
                        }
                    });

                    ui.add_enabled_ui(self.selected_preset.is_some(), |ui| {
                        if ui.button("Export Preset Definition...").clicked() {
                            self.export_preset_definition();
                        }
                    });
                }

                ui.separator();

                if ui.button("Save Project...").clicked() {
                    self.save_project();
                }
                if ui.button("Open Project...").clicked() {
                    self.open_project(ctx);
                }
            });
        });

        match self.mode {
            AppMode::Presets => self.presets_ui(ctx, top_ui),
            AppMode::NodeEditor => {
                self.node_editor.ui(ctx, top_ui);
            }
        }
    }
}

impl DitherApp {
    fn presets_ui(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        egui::Panel::left("presets").min_size(220.0).show_inside(ui, |ui| {
            ui.heading("Presets");
            ui.label(egui::RichText::new("Built-in dithering techniques").weak());
            ui.separator();

            ui.label("Pattern scale");
            let scale_changed = ui
                .add(egui::Slider::new(&mut self.pattern_scale, 1..=32).text("x"))
                .changed();
            ui.label(
                egui::RichText::new(
                    "Coarsens the dither pattern so it stays visible on high-resolution \
                     images -- 1x is native pixel-scale dithering, higher values dither at \
                     a downsampled resolution and block the result back up.",
                )
                .small()
                .weak(),
            );
            ui.separator();

            ui.add_enabled_ui(self.source.is_some(), |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    for preset in Preset::ALL {
                        let selected = self.selected_preset == Some(preset);
                        ui.vertical(|ui| {
                            if ui.selectable_label(selected, preset.label()).clicked() {
                                self.apply(ctx, preset);
                            }
                            ui.label(egui::RichText::new(preset.description()).small().weak());
                        });
                        ui.add_space(4.0);
                    }
                });
            });

            if self.source.is_none() {
                ui.separator();
                ui.label("Open an image to enable presets.");
            }

            // Re-apply the currently selected preset if just the scale
            // slider changed (rather than requiring a re-click).
            if scale_changed {
                if let Some(preset) = self.selected_preset {
                    self.apply(ctx, preset);
                }
            }
        });

        egui::Panel::bottom("status").show_inside(ui, |ui| {
            ui.label(&self.status);
        });

        egui::CentralPanel::default().show_inside(ui, |ui| {
            ui.columns(2, |columns| {
                columns[0].vertical_centered(|ui| {
                    ui.label("Source");
                    if let Some(tex) = &self.source_texture {
                        let available = ui.available_size();
                        ui.image((tex.id(), fit_within(tex.size_vec2(), available)));
                    } else {
                        ui.label("No image loaded.");
                    }
                });
                columns[1].vertical_centered(|ui| {
                    ui.label("Result");
                    if let Some(tex) = &self.result_texture {
                        let available = ui.available_size();
                        ui.image((tex.id(), fit_within(tex.size_vec2(), available)));
                    } else {
                        ui.label("Pick a preset to see a result.");
                    }
                });
            });
        });
    }
}

/// Scale `size` down to fit inside `bounds` while preserving aspect
/// ratio; never scales up.
fn fit_within(size: egui::Vec2, bounds: egui::Vec2) -> egui::Vec2 {
    if size.x <= 0.0 || size.y <= 0.0 || bounds.x <= 0.0 || bounds.y <= 0.0 {
        return size;
    }
    let scale = (bounds.x / size.x).min(bounds.y / size.y).min(1.0);
    size * scale
}
