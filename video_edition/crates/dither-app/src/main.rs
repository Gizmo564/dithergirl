//! Thin binary shell: all substance lives in the `dither_app` library
//! (see `lib.rs`) so headless tools (the `dither-video` batch renderer)
//! can reuse the same graph engine and node code. This just opens the
//! desktop window.

use dither_app::app;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1100.0, 700.0])
            .with_min_inner_size([700.0, 450.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Dither",
        options,
        Box::new(|cc| Ok(Box::new(app::DitherApp::new(cc)))),
    )
}
