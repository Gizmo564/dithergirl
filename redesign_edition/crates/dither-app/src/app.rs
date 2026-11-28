use std::path::{Path, PathBuf};

use dither_core::{Buffer, Preset};
use egui::{ColorImage, TextureHandle, TextureOptions};

use crate::node_editor::{AppAction, NodeEditorScreen};
use crate::node_editor::fit_within;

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
    /// When the current graph was last autosaved to the recovery file, so
    /// we only write every `AUTOSAVE_INTERVAL` rather than every frame.
    last_autosave: std::time::Instant,
    /// The loading screen shown until startup work is finished.
    startup: Option<Startup>,
}

/// Startup work, done one step per frame so the loading screen can show
/// what's happening (see `startup_ui`).
struct Startup {
    /// 0 presets, 1 GPU, 2 list previews (ffmpeg check starts in the background), 3 node previews, 4 done.
    step: usize,
    /// Whether the current step's message has been on screen for a frame
    /// (work for a step runs on the frame after its message appears).
    shown: bool,
    thumbs: Vec<crate::node_editor::EditorNodeTemplate>,
    next_thumb: usize,
    last_thumb: &'static str,
    /// Things worth telling the user (e.g. no GPU), kept on screen.
    notes: Vec<String>,
    started: std::time::Instant,
    step_started: std::time::Instant,
}

/// How often the working graph is written to the crash-recovery file.
const AUTOSAVE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(30);

impl DitherApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        dither_graph::set_codec_hook(crate::video::codec_roundtrip);
        let now = std::time::Instant::now();

        Self {
            mode: AppMode::NodeEditor,
            source_path: None,
            source: None,
            result: None,
            selected_preset: None,
            source_texture: None,
            result_texture: None,
            status: "Ready.".to_owned(),
            node_editor: NodeEditorScreen::new_gpu_deferred(),
            pattern_scale: 1,
            last_autosave: now,
            startup: Some(Startup {
                step: 0,
                shown: false,
                thumbs: Vec::new(),
                next_thumb: 0,
                last_thumb: "",
                notes: Vec::new(),
                started: now,
                step_started: now,
            }),
        }
    }

    /// The loading screen. Returns `true` while it's still showing.
    fn startup_ui(&mut self, ctx: &egui::Context, top_ui: &mut egui::Ui) -> bool {
        let Some(st) = self.startup.as_mut() else { return false };
        // 1) Do the step whose message was shown last frame.
        if st.shown {
            let finish_step = |st: &mut Startup, name: &str| {
                eprintln!("startup: {name} took {:.2}s", st.step_started.elapsed().as_secs_f32());
                st.step += 1;
                st.step_started = std::time::Instant::now();
            };
            match st.step {
                0 => {
                    self.status = match write_builtin_presets() {
                        Ok(dir) => format!("Ready. Built-in presets available in {}", dir.display()),
                        Err(e) => format!("Ready. (Could not write presets/ folder: {e})"),
                    };
                    finish_step(st, "presets");
                }
                1 => {
                    if self.node_editor.gpu_wanted() && !self.node_editor.startup_gpu() {
                        st.notes.push("No usable graphics card found, so effects run on the CPU (slower).".to_owned());
                    }
                    finish_step(st, "GPU");
                }
                2 => {
                    // Finding and checking ffmpeg took ~1.5 s (it verifies the
                    // 80 MB binaries), so it runs in the background; video
                    // features report a missing ffmpeg when you use them.
                    std::thread::spawn(|| {
                        let t0 = std::time::Instant::now();
                        let ok = crate::video::ensure_tools().is_ok();
                        eprintln!("startup: ffmpeg check (background) took {:.2}s, found: {ok}", t0.elapsed().as_secs_f32());
                    });
                    st.thumbs = self.node_editor.startup_thumbnails();
                    finish_step(st, "listing previews");
                }
                3 => {
                    // As many previews as fit in ~40 ms, so the bar keeps moving.
                    let t0 = std::time::Instant::now();
                    while st.next_thumb < st.thumbs.len() && t0.elapsed().as_millis() < 40 {
                        let t = st.thumbs[st.next_thumb];
                        st.last_thumb = self.node_editor.startup_make_thumbnail(ctx, t);
                        st.next_thumb += 1;
                    }
                    if st.next_thumb >= st.thumbs.len() {
                        finish_step(st, "node previews");
                    }
                }
                _ => {}
            }
        }
        if st.step >= 4 {
            eprintln!("startup: ready after {:.2}s", st.started.elapsed().as_secs_f32());
            self.startup = None;
            return false;
        }
        // 2) Show what happens next.
        let (done, total) = (st.step as f32 + if st.step == 3 { st.next_thumb as f32 / st.thumbs.len().max(1) as f32 } else { 0.0 }, 4.0);
        let line = match st.step {
            0 => "Setting up your presets folder...".to_owned(),
            1 => if self.node_editor.gpu_wanted() {
                "Starting the graphics card (GPU)... this can take a few seconds the first time.".to_owned()
            } else {
                "GPU is off in Settings; skipping.".to_owned()
            },
            2 => "Preparing the node library...".to_owned(),
            _ => {
                let n = st.thumbs.len();
                if st.next_thumb == 0 {
                    format!("Drawing the node library previews (0 of {n})...")
                } else {
                    format!("Drawing the node library previews ({} of {n}): {}", st.next_thumb, st.last_thumb)
                }
            }
        };
        let notes = st.notes.clone();
        st.shown = true;
        egui::CentralPanel::default().show_inside(top_ui, |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space((ui.available_height() * 0.3).max(20.0));
                crate::brand::wordmark(ui, 48.0);
                ui.label(egui::RichText::new(crate::brand::TAGLINE).weak());
                ui.add_space(24.0);
                ui.add(egui::ProgressBar::new(done / total).desired_width(420.0).show_percentage());
                ui.add_space(8.0);
                ui.label(line);
                for n in &notes {
                    ui.label(egui::RichText::new(n).small().color(egui::Color32::from_rgb(230, 170, 60)));
                }
                ui.add_space(16.0);
                ui.label(
                    egui::RichText::new("The first launch after an update takes longest; previews are saved for next time.")
                        .small()
                        .weak(),
                );
            });
        });
        ctx.request_repaint();
        true
    }

    /// Path of the crash-recovery autosave file (in the OS temp dir).
    fn autosave_path() -> PathBuf {
        std::env::temp_dir().join("dither_autosave.dithergraph")
    }

    /// Pictures loaded into nodes, saved beside the autosave as <uid>.png.
    fn autosave_images_dir() -> PathBuf {
        std::env::temp_dir().join("dither_autosave_images")
    }

    /// Periodically write the working graph to a recovery file so an
    /// unexpected exit (or a crash in an experimental feature) doesn't
    /// lose the session. Cheap: just the node graph, no image pixels, and
    /// only every `AUTOSAVE_INTERVAL`. Silent on failure -- autosave must
    /// never itself interrupt the user.
    fn maybe_autosave(&mut self) {
        if self.last_autosave.elapsed() < AUTOSAVE_INTERVAL {
            return;
        }
        self.last_autosave = std::time::Instant::now();
        let _ = self.node_editor.save_project(&Self::autosave_path(), self.source_path.clone());
        self.node_editor.save_autosave_images(&Self::autosave_images_dir());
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
            .add_filter(format!("{} Project", crate::brand::APP_NAME), &["json"])
            .save_file()
        else {
            return;
        };

        match self.node_editor.save_project(&path, self.source_path.clone()) {
            Ok(()) => {
                self.node_editor.note_recent(&path);
                self.status = format!("Project saved to {}", path.display());
            }
            Err(e) => self.status = format!("Save failed: {e}"),
        }
    }

    /// Load a project file, replacing the current graph and (if the
    /// project references one) reopening its source image. Switches to
    /// the Node Editor tab, since a loaded project is a graph first and
    /// only incidentally matches a named preset (if at all).
    fn open_project(&mut self, ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(format!("{} Project", crate::brand::APP_NAME), &["json"])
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

    /// Save just the node graph -- no source image, not even its path --
    /// as a reusable `.dithergraph` "look" file that can be applied to any
    /// future image or video. This is the content-independent counterpart
    /// to Save Project (which remembers the source image's path).
    fn save_node_map(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .set_file_name("untitled.dithergraph")
            .add_filter(format!("{} Node Map", crate::brand::APP_NAME), &["dithergraph"])
            .save_file()
        else {
            return;
        };
        match self.node_editor.save_project(&path, None) {
            Ok(()) => self.status = format!("Node map saved to {}", path.display()),
            Err(e) => self.status = format!("Save node map failed: {e}"),
        }
    }

    /// Load a `.dithergraph` node map, replacing the current graph but
    /// keeping whatever image/video is already loaded and re-applying the
    /// map to it (unlike Open Project, which reopens the map's own source).
    fn open_node_map(&mut self, ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter(format!("{} Node Map", crate::brand::APP_NAME), &["dithergraph"])
            .pick_file()
        else {
            return;
        };
        let existing_source = self.source.clone();
        match self.node_editor.load_project(ctx, &path) {
            Ok(_ignored_source_path) => {
                self.mode = AppMode::NodeEditor;
                self.selected_preset = None;
                // Re-apply the map to the image that's already open.
                if let Some(img) = existing_source {
                    self.node_editor.set_primary_source_image(img);
                    self.node_editor.reevaluate(ctx);
                }
                self.source = self.node_editor.primary_source_image();
                self.source_texture = self.source.as_ref().map(|b| make_texture(ctx, "source", b));
                if let Some(result) = self.node_editor.last_result() {
                    self.result_texture = Some(make_texture(ctx, "result", result));
                    self.result = Some(result.clone());
                }
                self.status = format!("Node map applied from {}", path.display());
            }
            Err(e) => self.status = format!("Open node map failed: {e}"),
        }
    }

    /// Full-resolution, non-editable raster export (see planning doc
    /// section 2: "Export" is a one-way flattened output, distinct from
    /// the future "Save Project" path).
    /// The finished, full-resolution image to export, regardless of which
    /// mode produced it. In Presets mode that's `self.result`; in Node
    /// Editor mode the preview may be downscaled for speed, so we ask the
    /// graph to re-render the active output at full resolution.
    fn current_export_buffer(&mut self, ctx: &egui::Context) -> Option<Buffer> {
        match self.mode {
            AppMode::Presets => self.result.clone(),
            AppMode::NodeEditor => self.node_editor.render_full(ctx),
        }
    }

    /// True when there's a finished result available to export right now
    /// (used to enable/disable the export buttons).
    fn has_exportable(&self) -> bool {
        match self.mode {
            AppMode::Presets => self.result.is_some(),
            AppMode::NodeEditor => self.node_editor.last_result().is_some(),
        }
    }

    /// A sensible default export filename stem, from the source image's
    /// name when known, else a generic fallback.
    fn export_stem(&self) -> String {
        self.source_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "dithered".to_owned())
    }

    fn export_image(&mut self, ctx: &egui::Context) {
        let Some(result) = self.current_export_buffer(ctx) else {
            self.status = "Nothing to export yet -- load an image and build/apply a look first.".to_owned();
            return;
        };

        let default_name = format!("{}_dithered.png", self.export_stem());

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

    /// Full-resolution vector export: the current result as an SVG (row
    /// run-length rects). Resolution-independent -- crisp at any zoom,
    /// ideal for 1-bit / duotone dithers headed for print or the web.
    fn export_svg(&mut self, ctx: &egui::Context) {
        let Some(result) = self.current_export_buffer(ctx) else {
            self.status = "Nothing to export yet -- load an image and build/apply a look first.".to_owned();
            return;
        };

        let default_name = format!("{}_dithered.svg", self.export_stem());

        if let Some(path) = rfd::FileDialog::new()
            .set_file_name(&default_name)
            .add_filter("SVG", &["svg"])
            .save_file()
        {
            let svg = dither_core::svg::to_svg(&result);
            match std::fs::write(&path, svg) {
                Ok(()) => self.status = format!("Exported SVG to {}", path.display()),
                Err(e) => self.status = format!("SVG export failed: {e}"),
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

/// GPU textures have a hard maximum dimension (8192 on most backends via
/// wgpu). Uploading a preview larger than that used to panic the whole
/// app with a wgpu validation error. This downsamples (by an integer box
/// factor) so neither side exceeds `MAX_TEXTURE_DIM` before the pixels
/// ever reach `load_texture` -- the on-disk export is unaffected, only
/// the on-screen preview is shrunk, and only when it's enormous.
pub const MAX_TEXTURE_DIM: u32 = 8192;

pub fn clamp_texture_buffer(buffer: &Buffer) -> std::borrow::Cow<'_, Buffer> {
    let biggest = buffer.width.max(buffer.height);
    if biggest <= MAX_TEXTURE_DIM || biggest == 0 {
        return std::borrow::Cow::Borrowed(buffer);
    }
    let factor = biggest.div_ceil(MAX_TEXTURE_DIM);
    std::borrow::Cow::Owned(dither_core::resize::downscale_box(buffer, factor))
}

fn make_texture(ctx: &egui::Context, name: &str, buffer: &Buffer) -> TextureHandle {
    let buffer = clamp_texture_buffer(buffer);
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

        if self.startup_ui(ctx, top_ui) {
            return;
        }
        self.maybe_autosave();

        // App-wide shortcuts (ignored while typing in a text field).
        if !ctx.egui_wants_keyboard_input() {
            let (save, open, export) = ctx.input_mut(|i| {
                (
                    i.consume_key(egui::Modifiers::COMMAND, egui::Key::S),
                    i.consume_key(egui::Modifiers::COMMAND, egui::Key::O),
                    i.consume_key(egui::Modifiers::COMMAND, egui::Key::E),
                )
            });
            if save {
                self.save_project();
            }
            if open {
                self.open_project(ctx);
            }
            if export && self.has_exportable() {
                self.export_image(ctx);
            }
        }

        // The node editor draws its own menu bar (File / Edit / Graph /
        // View / Render / Help); this classic toolbar only appears on the
        // Presets screen.
        if self.mode == AppMode::NodeEditor {
            self.node_editor.set_autosave_available(Self::autosave_path().exists());
            self.node_editor.ui(ctx, top_ui);
            for action in self.node_editor.take_app_actions() {
                let before = self.status.clone();
                self.run_app_action(ctx, action);
                if self.status != before {
                    self.node_editor.set_status(self.status.clone());
                }
            }
            return;
        }

        egui::Panel::top("top").show_inside(top_ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("< Back to the editor").clicked() {
                    self.mode = AppMode::NodeEditor;
                }
                ui.separator();

                if self.mode == AppMode::Presets && ui.button("Open Image...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Images", &["png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"])
                        .pick_file()
                    {
                        self.load_image(ctx, path);
                    }
                }

                // Export works in BOTH modes now: Presets exports its
                // `result`; Node Editor re-renders the active output at
                // full resolution (see `current_export_buffer`).
                let exportable = self.has_exportable();
                ui.add_enabled_ui(exportable, |ui| {
                    if ui.button("Export Image...").clicked() {
                        self.export_image(ctx);
                    }
                });
                ui.add_enabled_ui(exportable, |ui| {
                    if ui.button("Export SVG...").clicked() {
                        self.export_svg(ctx);
                    }
                });
                if ui
                    .button("Batch Folder...")
                    .on_hover_text("Run every image in a folder through the current look and save the results")
                    .clicked()
                {
                    if let Some(msg) = self.node_editor.batch_process(ctx) {
                        self.status = msg;
                    }
                }

                if self.mode == AppMode::Presets {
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

                ui.separator();

                if ui.button("Save Node Map...").on_hover_text(
                    "Save just the node graph (no image) as a reusable .dithergraph you can apply to other content."
                ).clicked() {
                    self.save_node_map();
                }
                if ui.button("Load Node Map...").on_hover_text(
                    "Apply a saved .dithergraph node map to the currently loaded image/video."
                ).clicked() {
                    self.open_node_map(ctx);
                }

                if Self::autosave_path().exists()
                    && ui
                        .button("Recover Autosave")
                        .on_hover_text("Reload the graph from the automatic crash-recovery file (saved every 30s).")
                        .clicked()
                {
                    self.recover_autosave(ctx);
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
    fn recover_autosave(&mut self, ctx: &egui::Context) {
        let path = Self::autosave_path();
        match self.node_editor.load_project(ctx, &path) {
            Ok(source_image_path) => {
                self.node_editor.restore_autosave_images(ctx, &Self::autosave_images_dir());
                self.mode = AppMode::NodeEditor;
                self.selected_preset = None;
                self.source_path = source_image_path;
                self.source = self.node_editor.primary_source_image();
                self.source_texture = self.source.as_ref().map(|b| make_texture(ctx, "source", b));
                if let Some(result) = self.node_editor.last_result() {
                    self.result_texture = Some(make_texture(ctx, "result", result));
                    self.result = Some(result.clone());
                }
                self.status = "Recovered graph from autosave.".to_owned();
            }
            Err(e) => self.status = format!("Recover failed: {e}"),
        }
    }

    /// Requests from the editor's menu bar / command palette.
    fn run_app_action(&mut self, ctx: &egui::Context, action: AppAction) {
        match action {
            AppAction::OpenImage => {
                let Some(path) = rfd::FileDialog::new()
                    .add_filter("Images", &["png", "jpg", "jpeg", "tiff", "tif", "bmp", "webp"])
                    .pick_file()
                else {
                    return;
                };
                match image::open(&path) {
                    Ok(img) => {
                        let buffer = Buffer::from_dynamic_image(&img);
                        self.source = Some(buffer.clone());
                        self.source_texture = Some(make_texture(ctx, "source", &buffer));
                        self.source_path = Some(path);
                        self.node_editor.open_image_buffer(ctx, buffer);
                    }
                    Err(e) => self.status = format!("Failed to open image: {e}"),
                }
            }
            AppAction::OpenProject => self.open_project(ctx),
            AppAction::SaveProject => self.save_project(),
            AppAction::SaveNodeMap => self.save_node_map(),
            AppAction::LoadNodeMap => self.open_node_map(ctx),
            AppAction::RecoverAutosave => self.recover_autosave(ctx),
            AppAction::ExportImage => self.export_image(ctx),
            AppAction::ExportSvg => self.export_svg(ctx),
            AppAction::BatchFolder => {
                if let Some(msg) = self.node_editor.batch_process(ctx) {
                    self.status = msg;
                }
            }
            AppAction::ShowPresets => self.mode = AppMode::Presets,
        }
    }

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


