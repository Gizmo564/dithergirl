//! Everything that names or brands the app lives here, so a rename is a
//! one-file edit plus dropping images into `brand/` (see brand/README.md).
//!
//! The packaging script (`scripts/make_mac_app.sh`) reads `APP_NAME` and
//! `BUNDLE_ID` straight out of this file, so the .app bundle follows too.

use std::path::PathBuf;

/// Shown in the window title, About box, welcome screen and file dialogs.
pub const APP_NAME: &str = "Dither Girl";
/// The wordmark text drawn when no `brand/logo.png` exists (H2 style:
/// lowercase with an accent-coloured dot).
pub const WORDMARK: &str = "dithergirl";
/// Reverse-DNS id for the macOS bundle.
pub const BUNDLE_ID: &str = "app.dithergirl.desktop";
pub const TAGLINE: &str = "Node-based dithering, glitch and video looks";
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Optional links. Empty strings hide the matching Help-menu entries.
pub const WEBSITE: &str = "";
pub const DOCS_URL: &str = "";
pub const SUPPORT_URL: &str = "";
pub const COPYRIGHT: &str = "(c) 2026 gizmo564 - GPL-3.0 - not affiliated with Dither Boy or Studio AAA";
/// Folder in your home directory for settings, templates and recents.
/// Leave this alone once people use the app: changing it "loses" their
/// saved templates and settings (they stay in the old folder).
pub const DATA_DIR_NAME: &str = "DitherTemplates";

/// Where brand images are looked for, in order: next to the executable,
/// the macOS bundle's Resources folder, then the project's `brand/`.
fn asset_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            dirs.push(d.join("brand"));
            dirs.push(d.join("../Resources/brand"));
            dirs.push(d.join("../Resources"));
        }
    }
    dirs.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../brand"));
    dirs
}

pub fn asset_path(file: &str) -> Option<PathBuf> {
    asset_dirs().into_iter().map(|d| d.join(file)).find(|p| p.is_file())
}

/// Decode a brand PNG as RGBA8 (`None` if it isn't there yet).
pub fn load_rgba(file: &str) -> Option<(Vec<u8>, u32, u32)> {
    let img = image::open(asset_path(file)?).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    Some((img.into_raw(), w, h))
}

/// Window / Dock icon from `brand/icon.png`, if provided.
pub fn window_icon() -> Option<egui::IconData> {
    let (rgba, width, height) = load_rgba("icon.png")?;
    Some(egui::IconData { rgba, width, height })
}

/// The logo texture (`brand/logo.png`), loaded once per context.
pub fn logo_texture(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let id = egui::Id::new("brand_logo_texture");
    if let Some(t) = ctx.data(|d| d.get_temp::<Option<egui::TextureHandle>>(id)) {
        return t;
    }
    let tex = load_rgba("logo.png").map(|(px, w, h)| {
        let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px);
        ctx.load_texture("brand_logo", img, egui::TextureOptions::LINEAR)
    });
    ctx.data_mut(|d| d.insert_temp(id, tex.clone()));
    tex
}

/// Draw the brand mark at `height` px: the logo (`brand/logo.png`) when
/// present, followed by the lowercase wordmark with an accent dot.
pub fn wordmark(ui: &mut egui::Ui, height: f32) -> egui::Response {
    let accent = ui.visuals().selection.stroke.color;
    let text_color = ui.visuals().strong_text_color();
    let logo = logo_texture(ui.ctx());
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 1.0;
        if let Some(tex) = logo {
            let s = tex.size_vec2();
            let h = height * 1.4;
            ui.add(egui::Image::new((tex.id(), egui::vec2(s.x * h / s.y.max(1.0), h))));
            ui.add_space(5.0);
        }
        ui.label(egui::RichText::new(WORDMARK).size(height * 0.8).strong().color(text_color));
        let (rect, _) = ui.allocate_exact_size(egui::vec2(height * 0.3, height * 0.8), egui::Sense::hover());
        let r = height * 0.11;
        ui.painter().circle_filled(egui::pos2(rect.center().x, rect.bottom() - r * 1.6), r, accent);
    })
    .response
}

/// Open a URL or file with the system's default handler.
pub fn open_external(target: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(target).spawn();
    #[cfg(target_os = "windows")]
    let r = std::process::Command::new("cmd").args(["/C", "start", "", target]).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(target).spawn();
    r.map(|_| ()).map_err(|e| format!("Couldn't open {target}: {e}"))
}
