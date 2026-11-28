// Release builds on Windows run without a console window behind the app.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

//! Thin binary shell: all substance lives in the `dither_app` library
//! (see `lib.rs`); this just opens the desktop window.

use dither_app::{app, brand};

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title(brand::APP_NAME)
        .with_inner_size([1100.0, 700.0])
        .with_min_inner_size([700.0, 450.0]);
    if let Some(icon) = brand::window_icon() {
        viewport = viewport.with_icon(icon);
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };

    eframe::run_native(
        brand::APP_NAME,
        options,
        Box::new(|cc| Ok(Box::new(app::DitherApp::new(cc)))),
    )
}
